"""Shared helpers for the Food Recognition project (Food-101 subset).

Everything that must be IDENTICAL across models (split, seed, preprocessing,
training budget, metrics) lives here so the comparison is fair.
"""
from __future__ import annotations

import copy
import io
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FOOD_DIR = RAW_DIR / "food-101"
IMAGES_DIR = FOOD_DIR / "images"
SPLITS_FILE = DATA_DIR / "splits.json"
ORGANIZED_DIR = DATA_DIR / "organized"     # readable copy: training_images / validation_images / testing_images
DEMO_DIR = ROOT / "demo_images"            # a few held-out test photos to try the API / front end / webcam
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "docs" / "figures"
for _d in (MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Global configuration (documented in the README, same for every model)
# --------------------------------------------------------------------------
SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
FE_EPOCHS = 5            # phase 1: feature extraction (frozen backbone)
FE_LR = 1e-3
FT_EPOCHS = 8            # phase 2: fine-tuning (all layers)
LR_CANDIDATES = [3e-4, 1e-4, 3e-5]   # hyper-parameter search for phase 2
TUNE_EPOCHS = 2
WEIGHT_DECAY = 1e-4
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Dataset variant: 10 visually similar / fine-grained Food-101 classes.
# >>> Change this list to create YOUR team's own variant (then re-run notebook 00). <<<
CLASSES = [
    "apple_pie", "cheesecake", "chocolate_cake", "tiramisu", "waffles",
    "pancakes", "french_toast", "hamburger", "pizza", "sushi",
]

# The 5 architectures compared (all from the allowed CV pool, all in torchvision)
ARCHS = ["mobilenet_v2", "efficientnet_b0", "resnet50", "densenet121", "convnext_tiny"]


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------
# Data: download, split, dataset, transforms
# --------------------------------------------------------------------------
def download_food101() -> None:
    """Download Food-101 (~5 GB) with torchvision if it is not there yet."""
    from torchvision.datasets import Food101

    if IMAGES_DIR.exists():
        print("Food-101 already present at", FOOD_DIR)
        return
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    Food101(root=str(RAW_DIR), split="train", download=True)
    print("Downloaded to", FOOD_DIR)


def _read_meta(name: str) -> list[str]:
    path = FOOD_DIR / "meta" / f"{name}.txt"
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def build_splits(classes=CLASSES, val_per_class: int = 150, seed: int = SEED) -> dict:
    """Official Food-101 train list -> train/val (stratified); official test list -> test."""
    rng = random.Random(seed)
    cls_idx = {c: i for i, c in enumerate(classes)}
    by_class = {c: [] for c in classes}
    for item in _read_meta("train"):
        c = item.split("/")[0]
        if c in cls_idx:
            by_class[c].append(item)
    test_items = [x for x in _read_meta("test") if x.split("/")[0] in cls_idx]

    train_items, val_items = [], []
    for c in classes:
        items = sorted(by_class[c])
        rng.shuffle(items)
        val_items += items[:val_per_class]
        train_items += items[val_per_class:]

    def pack(items):
        return [{"path": f"{x}.jpg", "label": cls_idx[x.split("/")[0]]} for x in items]

    splits = {
        "classes": list(classes), "seed": seed,
        "train": pack(train_items), "val": pack(val_items), "test": pack(test_items),
    }
    SPLITS_FILE.write_text(json.dumps(splits))
    return splits


def load_splits() -> dict:
    if not SPLITS_FILE.exists():
        raise FileNotFoundError("data/splits.json not found - run notebooks/00_data_and_baselines.ipynb first.")
    return json.loads(SPLITS_FILE.read_text())


def organize_images(demo_per_class: int = 3) -> None:
    """Copy the selected images into clearly named folders (optional, for humans).

    data/organized/training_images/<class>/<class>_train_0001.jpg   (same for validation_images, testing_images)
    demo_images/demo_<class>_1.jpg   -> a few TEST photos the model never trained on, for trying the API / web UI / webcam.
    Training still reads from data/raw through splits.json; this is just a readable copy.
    """
    import shutil

    splits = load_splits()
    classes = splits["classes"]
    folders = {"train": "training_images", "val": "validation_images", "test": "testing_images"}
    counters: dict = {}
    for split, folder in folders.items():
        for r in splits[split]:
            c = classes[r["label"]]
            counters[(split, c)] = counters.get((split, c), 0) + 1
            dst = ORGANIZED_DIR / folder / c / f"{c}_{split}_{counters[(split, c)]:04d}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(IMAGES_DIR / r["path"], dst)

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    for ci, c in enumerate(classes):
        items = [r for r in splits["test"] if r["label"] == ci]
        rng.shuffle(items)
        for k, r in enumerate(items[:demo_per_class], 1):
            shutil.copy2(IMAGES_DIR / r["path"], DEMO_DIR / f"demo_{c}_{k}.jpg")
    print("Organized images ->", ORGANIZED_DIR, "| demo images ->", DEMO_DIR)


class Clahe:
    """OpenCV technique: CLAHE (contrast-limited adaptive histogram equalisation)
    on the lightness channel of the LAB colour space. Same call at train and test time."""

    def __init__(self, clip: float = 2.0, grid: int = 8):
        self.clip, self.grid = clip, grid

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img.convert("RGB"))
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=self.clip, tileGridSize=(self.grid, self.grid)).apply(l)
        return Image.fromarray(cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB))


def get_eval_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), Clahe(),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])


def get_train_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)), Clahe(),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.02),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])


class FoodDataset(Dataset):
    def __init__(self, records, transform=None):
        self.records, self.transform = records, transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        img = Image.open(IMAGES_DIR / r["path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, r["label"]


def _seed_worker(_):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_loader(ds, shuffle: bool = False, batch_size: int = BATCH_SIZE) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(SEED)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=4,
        pin_memory=torch.cuda.is_available(), generator=g, worker_init_fn=_seed_worker,
    )


def get_loaders(splits: dict | None = None):
    """Returns (datasets, loaders). Loaders only for train/val: the test loader is
    deliberately NOT created here so the test set is touched only in the final evaluation."""
    splits = splits or load_splits()
    datasets = {
        "train": FoodDataset(splits["train"], get_train_transform()),
        "val": FoodDataset(splits["val"], get_eval_transform()),
        "test": FoodDataset(splits["test"], get_eval_transform()),
    }
    loaders = {"train": make_loader(datasets["train"], shuffle=True), "val": make_loader(datasets["val"])}
    return datasets, loaders


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class MLPBaseline(nn.Module):
    """Baseline 1: plain MLP on a 32x32 down-sampled image (no convolutions)."""

    def __init__(self, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(32), nn.Flatten(),
            nn.Linear(3 * 32 * 32, 1024), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class CustomCNN(nn.Module):
    """Baseline 2: small CNN trained from scratch (4 conv blocks + global pooling)."""

    def __init__(self, n_classes: int):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


_HEADS = {
    "mobilenet_v2": lambda m: m.classifier[1],
    "efficientnet_b0": lambda m: m.classifier[1],
    "resnet50": lambda m: m.fc,
    "densenet121": lambda m: m.classifier,
    "convnext_tiny": lambda m: m.classifier[2],
    "vgg16": lambda m: m.classifier[6],
}


def get_head(model: nn.Module, name: str) -> nn.Module:
    return _HEADS[name](model)


def build_model(name: str, n_classes: int, pretrained: bool = True) -> nn.Module:
    """ImageNet-pretrained torchvision model with a new n_classes head."""
    m = models.get_model(name, weights="DEFAULT" if pretrained else None)
    head = get_head(m, name)
    new = nn.Linear(head.in_features, n_classes)
    if name in ("mobilenet_v2", "efficientnet_b0"):
        m.classifier[1] = new
    elif name == "resnet50":
        m.fc = new
    elif name == "densenet121":
        m.classifier = new
    elif name == "convnext_tiny":
        m.classifier[2] = new
    elif name == "vgg16":
        m.classifier[6] = new
    else:
        raise ValueError(f"Unknown architecture {name}")
    return m


def freeze_backbone(model: nn.Module, name: str) -> None:
    """Feature extraction: only the new classification head is trainable."""
    for p in model.parameters():
        p.requires_grad = False
    for p in get_head(model, name).parameters():
        p.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = True


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


def model_size_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6


# --------------------------------------------------------------------------
# Training / evaluation
# --------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader, device):
    """Returns y_true, y_pred, probabilities, mean loss."""
    model.eval().to(device)
    ys, ps, probs, total = [], [], [], 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x).float()
        total += F.cross_entropy(out, y, reduction="sum").item()
        pr = out.softmax(1)
        ys.append(y.cpu().numpy())
        ps.append(pr.argmax(1).cpu().numpy())
        probs.append(pr.cpu().numpy())
    y_true, y_pred = np.concatenate(ys), np.concatenate(ps)
    return y_true, y_pred, np.concatenate(probs), total / len(y_true)


def run_phase(model, name, loaders, epochs, lr, device, frozen=False, tag="", verbose=True):
    """Train for `epochs` with AdamW + cosine LR. Keeps the best-validation weights.
    frozen=True keeps the backbone (incl. BatchNorm statistics) in eval mode."""
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, best_acc, best_state = [], -1.0, None
    start = time.time()
    for epoch in range(1, epochs + 1):
        if frozen and name is not None:
            model.eval()
            get_head(model, name).train()
        else:
            model.train()
        tl, tc, n = 0.0, 0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * x.size(0)
            tc += (out.argmax(1) == y).sum().item()
            n += x.size(0)
        sched.step()
        yt, yp, _, vl = predict(model, loaders["val"], device)
        va = float((yt == yp).mean())
        row = {"phase": tag, "epoch": epoch, "train_loss": tl / n, "train_acc": tc / n, "val_loss": vl, "val_acc": va}
        history.append(row)
        if va > best_acc:
            best_acc, best_state = va, copy.deepcopy(model.state_dict())
        if verbose:
            print(f"[{tag}] epoch {epoch:02d}/{epochs} | train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} "
                  f"| val loss {vl:.4f} acc {va:.4f}")
    model.load_state_dict(best_state)
    return history, time.time() - start


def tune_finetune_lr(model, name, loaders, device, candidates=LR_CANDIDATES, epochs=TUNE_EPOCHS):
    """Small hyper-parameter search: short fine-tuning run per learning rate, picked on VALIDATION accuracy."""
    base = copy.deepcopy(model.state_dict())
    rows = []
    for lr in candidates:
        model.load_state_dict(base)
        unfreeze_all(model)
        hist, t = run_phase(model, name, loaders, epochs, lr, device, frozen=False, tag="tune", verbose=False)
        rows.append({"lr": lr, "best_val_acc": max(h["val_acc"] for h in hist), "seconds": round(t)})
    model.load_state_dict(base)
    unfreeze_all(model)
    best = max(rows, key=lambda r: r["best_val_acc"])["lr"]
    return best, rows


def compute_metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "precision_macro": float(p),
            "recall_macro": float(r), "f1_macro": float(f)}


def report_text(y_true, y_pred, classes) -> str:
    from sklearn.metrics import classification_report

    return classification_report(y_true, y_pred, target_names=classes, digits=3, zero_division=0)


def per_class_table(y_true, y_pred, classes) -> pd.DataFrame:
    from sklearn.metrics import precision_recall_fscore_support

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(classes)), zero_division=0)
    return pd.DataFrame({"class": classes, "precision": p, "recall": r, "f1": f, "support": s}).round(3).sort_values("f1")


def top_confusions(y_true, y_pred, classes, k: int = 5):
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    np.fill_diagonal(cm, 0)
    flat = [(classes[i], classes[j], int(cm[i, j])) for i in range(len(classes)) for j in range(len(classes)) if cm[i, j]]
    return sorted(flat, key=lambda t: -t[2])[:k]


@torch.no_grad()
def measure_inference_ms(model, device, runs: int = 50, warmup: int = 10) -> float:
    """Average forward-pass time for ONE 224x224 image (batch size 1, preprocessing excluded)."""
    m = copy.deepcopy(model).to(device).eval()
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    for _ in range(warmup):
        m(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(runs):
        m(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1000


def build_result(name, kind, model, y_true, y_pred, train_time_s, extra=None) -> dict:
    res = {"name": name, "type": kind, **compute_metrics(y_true, y_pred),
           "params": count_params(model), "size_mb": round(model_size_mb(model), 2),
           "train_time_s": round(train_time_s, 1),
           "inference_ms_cpu": round(measure_inference_ms(model, torch.device("cpu")), 2),
           "inference_ms_gpu": None, "hardware": "cpu", "seed": SEED}
    if torch.cuda.is_available():
        res["inference_ms_gpu"] = round(measure_inference_ms(model, torch.device("cuda")), 2)
        res["hardware"] = torch.cuda.get_device_name(0)
    res.update(extra or {})
    return res


def save_results(name: str, result: dict) -> Path:
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(result, indent=2))
    return path


def load_results_df() -> pd.DataFrame:
    rows = []
    for p in sorted(RESULTS_DIR.glob("*.json")):
        d = json.loads(p.read_text())
        if "f1_macro" in d:
            rows.append(d)
    return pd.DataFrame(rows)


def best_model_name(available=None):
    """Best pretrained model by test macro-F1 (optionally restricted to `available` names)."""
    df = load_results_df()
    if df.empty:
        return None
    df = df[df["type"] == "pretrained"]
    if available is not None:
        df = df[df["name"].isin(list(available))]
    return None if df.empty else df.sort_values("f1_macro", ascending=False).iloc[0]["name"]


def save_checkpoint(model, name, classes) -> Path:
    path = MODELS_DIR / f"{name}.pt"
    torch.save({"arch": name, "classes": list(classes), "img_size": IMG_SIZE,
                "state_dict": model.state_dict()}, path)
    return path


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def plot_history(history, title, save_as=None):
    import matplotlib.pyplot as plt

    df = pd.DataFrame(history).reset_index(drop=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(df["train_loss"], label="train"); ax[0].plot(df["val_loss"], label="val"); ax[0].set_title("Loss")
    ax[1].plot(df["train_acc"], label="train"); ax[1].plot(df["val_acc"], label="val"); ax[1].set_title("Accuracy")
    switch = df.index[df["phase"] != df["phase"].iloc[0]]
    for a in ax:
        if len(switch):
            a.axvline(switch[0] - 0.5, color="gray", ls="--", label="start fine-tuning")
        a.set_xlabel("epoch (feature extraction, then fine-tuning)"); a.legend(); a.grid(alpha=.3)
    fig.suptitle(title); fig.tight_layout()
    if save_as:
        fig.savefig(FIGURES_DIR / save_as, dpi=150)
    plt.show()


def plot_confusion(y_true, y_pred, classes, title, save_as=None):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(7.5, 7))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=classes, xticks_rotation=45,
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(title); fig.tight_layout()
    if save_as:
        fig.savefig(FIGURES_DIR / save_as, dpi=150)
    plt.show()


# --------------------------------------------------------------------------
# Explainability: Grad-CAM
# --------------------------------------------------------------------------
_CAM_LAYERS = {
    "mobilenet_v2": lambda m: m.features[-1],
    "efficientnet_b0": lambda m: m.features[-1],
    "resnet50": lambda m: m.layer4[-1],
    "densenet121": lambda m: m.features.denseblock4,
    "convnext_tiny": lambda m: m.features[-1],
    "vgg16": lambda m: m.features[29],
}


class GradCAM:
    """Minimal Grad-CAM (Selvaraju et al., 2017) on the last convolutional stage."""

    def __init__(self, model: nn.Module, name: str):
        self.model = model.eval()
        for mod in model.modules():            # in-place ops break gradient hooks
            if hasattr(mod, "inplace"):
                mod.inplace = False
        for p in model.parameters():
            p.requires_grad_(True)
        self.acts, self.grads = None, None
        self._h = _CAM_LAYERS[name](model).register_forward_hook(self._forward_hook)

    def _forward_hook(self, _m, _i, out):
        self.acts = out.detach()
        out.register_hook(lambda g: setattr(self, "grads", g.detach()))

    def close(self):
        self._h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            probs = logits.softmax(1)
            idx = int(logits.argmax(1)) if class_idx is None else class_idx
            logits[0, idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), idx, probs[0].detach().cpu().numpy()


def denormalize(t: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (t.cpu().mul(std).add(mean).clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def overlay_cam(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    heat = cv2.resize(heat, (img_rgb.shape[1], img_rgb.shape[0]))
    return np.uint8((1 - alpha) * img_rgb + alpha * heat)


def show_gradcam_examples(model, name, dataset, y_true, y_pred, classes, device,
                          n_correct: int = 4, n_wrong: int = 4, save_as=None):
    """Grad-CAM on correct (top row) and incorrect (bottom row) test predictions."""
    import matplotlib.pyplot as plt

    rng = np.random.RandomState(SEED)
    correct = rng.permutation(np.where(y_true == y_pred)[0])[:n_correct]
    wrong = rng.permutation(np.where(y_true != y_pred)[0])[:n_wrong]
    cols = max(len(correct), len(wrong), 1)
    fig, axes = plt.subplots(2, cols, figsize=(3.2 * cols, 6.8), squeeze=False)
    cam = GradCAM(model.to(device), name)
    for row, idxs, label in ((0, correct, "correct"), (1, wrong, "WRONG")):
        for col in range(cols):
            ax = axes[row, col]; ax.axis("off")
            if col >= len(idxs):
                continue
            i = int(idxs[col])
            x, _ = dataset[i]
            heat, pred, _ = cam(x.unsqueeze(0).to(device))
            ax.imshow(overlay_cam(denormalize(x), heat))
            ax.set_title(f"{label}\nTrue: {classes[y_true[i]]}\nPred: {classes[pred]}", fontsize=9,
                         color="green" if row == 0 else "red")
    cam.close()
    fig.suptitle(f"Grad-CAM - {name}"); fig.tight_layout()
    if save_as:
        fig.savefig(FIGURES_DIR / save_as, dpi=150)
    plt.show()
