"""Shared code for the DTD project: data, fixed split, CLIP encoding, evaluation."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SEED = 0
DATASET_ID = "tanganke/dtd"
CLIP_CHECKPOINT = "openai/clip-vit-base-patch32"
VAL_FRACTION = 0.2  # used only if the dataset has no validation split
SPLIT_FILE = Path("splits/dtd_splits.json")
CACHE_DIR = Path("cache")
RESULTS_FILE = Path("results/results.jsonl")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- data
def load_dtd():
    from datasets import load_dataset
    return load_dataset(DATASET_ID)


def get_class_names(ds) -> list[str]:
    """Class names in label-index order. Verify visually with show_one_per_class."""
    feat = next(iter(ds.values())).features["label"]
    if not hasattr(feat, "names"):
        raise ValueError(f"label feature is {type(feat).__name__}, not ClassLabel")
    names = list(feat.names)
    assert len(names) == 47, f"DTD must have 47 classes, got {len(names)}"
    return names


def make_or_load_splits(ds, seed: int = SEED) -> dict:
    """Fixed train/val/test indices. Created once, then always read from SPLIT_FILE."""
    if SPLIT_FILE.exists():
        return json.loads(SPLIT_FILE.read_text())

    from sklearn.model_selection import train_test_split

    if "validation" in ds:
        splits = {
            "source": {"train": "train", "val": "validation", "test": "test"},
            "train": list(range(len(ds["train"]))),
            "val": list(range(len(ds["validation"]))),
        }
    else:
        # stratified: the same share of every class goes to val
        labels = np.array(ds["train"]["label"])
        tr, va = train_test_split(
            np.arange(len(labels)), test_size=VAL_FRACTION,
            stratify=labels, random_state=seed,
        )
        splits = {
            "source": {"train": "train", "val": "train", "test": "test"},
            "train": sorted(tr.tolist()),
            "val": sorted(va.tolist()),
        }
    splits["test"] = list(range(len(ds["test"])))
    splits["seed"] = seed
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(splits))
    return splits


def get_split(ds, splits: dict, name: str):
    return ds[splits["source"][name]].select(splits[name])


def split_summary(ds, splits: dict) -> dict:
    out = {}
    for name in ("train", "val", "test"):
        labels = np.array(get_split(ds, splits, name)["label"])
        counts = np.bincount(labels, minlength=47)
        out[name] = {"n": int(len(labels)), "min_per_class": int(counts.min()),
                     "max_per_class": int(counts.max())}
    return out


def show_one_per_class(dataset, class_names, path="figures/one_per_class.png"):
    """One image per class, titled with its name, to check the index -> name mapping."""
    import matplotlib.pyplot as plt

    labels = np.array(dataset["label"])
    fig, axes = plt.subplots(6, 8, figsize=(16, 12))
    for ax in axes.flat:
        ax.axis("off")
    for c, ax in zip(range(len(class_names)), axes.flat):
        i = int(np.flatnonzero(labels == c)[0])
        ax.imshow(dataset[i]["image"].convert("RGB"))
        ax.set_title(f"{c}: {class_names[c]}", fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    return fig


# ---------------------------------------------------------------- CLIP
def load_clip(device: str | None = None):
    from transformers import CLIPModel, CLIPProcessor
    device = device or get_device()
    model = CLIPModel.from_pretrained(CLIP_CHECKPOINT).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_CHECKPOINT)
    return model, processor


def image_features(model, pixel_values: torch.Tensor) -> torch.Tensor:
    # get_image_features() changes its return type between transformers versions
    out = model.vision_model(pixel_values=pixel_values)
    return F.normalize(model.visual_projection(out.pooler_output), dim=-1)


@torch.no_grad()
def text_features(model, tokenizer, texts: list[str], device: str) -> torch.Tensor:
    tok = tokenizer(texts, padding=True, return_tensors="pt").to(device)
    out = model.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
    return F.normalize(model.text_projection(out.pooler_output), dim=-1)


@torch.no_grad()
def encode_images_cached(model, processor, dataset, name: str,
                         batch_size: int = 128, device: str | None = None) -> dict:
    """Normalised image embeddings, cached to cache/<name>_<model>.pt."""
    device = device or get_device()
    path = CACHE_DIR / f"{name}_{CLIP_CHECKPOINT.split('/')[-1]}.pt"
    if path.exists():
        return torch.load(path)

    feats, labels = [], []
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for start in range(0, len(dataset), batch_size):
        batch = dataset[start:start + batch_size]
        images = [im.convert("RGB") for im in batch["image"]]
        px = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        feats.append(image_features(model, px).float().cpu())
        labels.extend(batch["label"])
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0

    result = {"feats": torch.cat(feats), "labels": torch.tensor(labels),
              "seconds": seconds, "gpu": gpu_name()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, path)
    return result


@torch.no_grad()
def zeroshot_weights(model, tokenizer, class_names, templates, device) -> torch.Tensor:
    """(C, d) classifier: mean of each class's prompt embeddings, re-normalised."""
    rows = []
    for name in class_names:
        e = text_features(model, tokenizer, [t.format(name) for t in templates], device)
        rows.append(F.normalize(e.mean(0), dim=-1))
    return torch.stack(rows).float().cpu()


# ---------------------------------------------------------------- evaluation
def evaluate(y_true, y_pred, n_classes: int = 47) -> dict:
    """The one evaluation function used by all experiments."""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(n_classes))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "per_class_f1": f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0).tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "n": int(len(y_true)),
    }


def top_confusions(confusion, class_names, k: int = 10):
    cm = np.array(confusion)
    np.fill_diagonal(cm, 0)
    idx = np.dstack(np.unravel_index(np.argsort(cm.ravel())[::-1][:k], cm.shape))[0]
    return [(class_names[t], class_names[p], int(cm[t, p])) for t, p in idx]


def paired_bootstrap(y_true, pred_a, pred_b, n_boot: int = 2000, seed: int = SEED) -> dict:
    """Accuracy difference B - A with a 95% CI, resampling the same images."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y_true, pred_a, pred_b))
    ca, cb = (a == y).astype(float), (b == y).astype(float)
    n = len(y)
    idx = rng.integers(0, n, (n_boot, n))
    diffs = (cb[idx] - ca[idx]).mean(axis=1)
    return {"diff": float((cb - ca).mean()),
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}


def log_result(experiment: str, split: str, config: dict, metrics: dict, **extra) -> None:
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "experiment": experiment,
           "split": split, "config": config,
           "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], **extra}
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
