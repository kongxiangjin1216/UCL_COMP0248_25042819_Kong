import os
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch

from src.model import GestureNet
from src.dataloader import make_train_val_loaders, make_test_loader
from src.evaluate import evaluate_epoch

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

LOG_PATH = r"outputs/logs/baseline_rgb.jsonl"
OUT_DIR  = r"outputs/plots"

FINAL_DATA_ROOT = r"final_data"
CKPT_PATH = r"outputs/models/baseline_rgb_best.pt"
SPLIT_JSON_PATH = r"outputs/splits/split_seed42_val0.20_all.json"

EVAL_SPLIT = "val"
BATCH_SIZE = 32
NUM_WORKERS = 0
USE_DEPTH = False


CLASS_NAMES = [
    "G01_call", "G02_dislike", "G03_like", "G04_ok", "G05_one",
    "G06_palm", "G07_peace", "G08_rock", "G09_stop", "G10_two"
]


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def smooth(y, w=5):
    if len(y) < w or w <= 1:
        return y
    kernel = np.ones(w, dtype=np.float64) / float(w)
    return np.convolve(y, kernel, mode="same")


def plot_training_curves(rows, out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    epoch = np.array([r["epoch"] for r in rows], dtype=np.int64)

    train_loss = np.array([r["train_loss"] for r in rows], dtype=np.float64)
    cls_acc    = np.array([r["val_cls_acc"] for r in rows], dtype=np.float64)
    cls_f1     = np.array([r["val_cls_macro_f1"] for r in rows], dtype=np.float64)
    bbox_iou   = np.array([r["val_bbox_mean_iou"] for r in rows], dtype=np.float64)
    bbox_acc05 = np.array([r["val_bbox_acc_iou_0.5"] for r in rows], dtype=np.float64)
    seg_iou    = np.array([r["val_seg_mean_iou"] for r in rows], dtype=np.float64)
    seg_dice   = np.array([r["val_seg_dice"] for r in rows], dtype=np.float64)
    t_sec      = np.array([r.get("time_sec", np.nan) for r in rows], dtype=np.float64)

    fig, ax = plt.subplots(2, 3, figsize=(14, 7))

    # row 0
    ax[0, 0].plot(epoch, train_loss, linewidth=1.2)
    ax[0, 0].plot(epoch, smooth(train_loss), linewidth=2.0)
    ax[0, 0].set_title("train_loss")

    ax[0, 1].plot(epoch, cls_acc, linewidth=1.2)
    ax[0, 1].plot(epoch, smooth(cls_acc), linewidth=2.0)
    ax[0, 1].set_title("val_cls_acc")

    ax[0, 2].plot(epoch, bbox_iou, linewidth=1.2)
    ax[0, 2].plot(epoch, smooth(bbox_iou), linewidth=2.0)
    ax[0, 2].set_title("val_bbox_mean_iou")

    # row 1
    ax[1, 0].plot(epoch, bbox_acc05, linewidth=1.2)
    ax[1, 0].plot(epoch, smooth(bbox_acc05), linewidth=2.0)
    ax[1, 0].set_title("val_bbox_acc@0.5")

    ax[1, 1].plot(epoch, seg_iou, linewidth=1.2)
    ax[1, 1].plot(epoch, smooth(seg_iou), linewidth=2.0)
    ax[1, 1].set_title("val_seg_mean_iou")

    ax[1, 2].plot(epoch, seg_dice, linewidth=1.2)
    ax[1, 2].plot(epoch, smooth(seg_dice), linewidth=2.0)
    ax[1, 2].set_title("val_seg_dice")

    for a in ax.flat:
        a.grid(True, linewidth=0.3)
        a.set_xlabel("epoch")

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "results.png"), dpi=200)
    plt.close(fig)

    # loss.png
    fig = plt.figure(figsize=(6,4))
    plt.plot(epoch, train_loss, linewidth=1.2, label="train_loss")
    plt.plot(epoch, smooth(train_loss), linewidth=2.0, label="train_loss_smooth")
    plt.title("Train Loss")
    plt.grid(True, linewidth=0.3)
    plt.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "loss.png"), dpi=200)
    plt.close(fig)

    # metrics.png
    fig = plt.figure(figsize=(9,5))
    plt.plot(epoch, cls_acc, label="val_cls_acc", linewidth=1.2)
    plt.plot(epoch, cls_f1, label="val_cls_macro_f1", linewidth=1.2)
    plt.plot(epoch, bbox_iou, label="val_bbox_mean_iou", linewidth=1.2)
    plt.plot(epoch, bbox_acc05, label="val_bbox_acc@0.5", linewidth=1.2)
    plt.plot(epoch, seg_iou, label="val_seg_mean_iou", linewidth=1.2)
    plt.plot(epoch, seg_dice, label="val_seg_dice", linewidth=1.2)
    plt.title("Validation Metrics")
    plt.grid(True, linewidth=0.3)
    plt.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "metrics.png"), dpi=200)
    plt.close(fig)

    fig = plt.figure(figsize=(6,4))
    plt.plot(epoch, t_sec, linewidth=1.2)
    plt.title("Epoch Time (sec)")
    plt.grid(True, linewidth=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "speed.png"), dpi=200)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names, save_path: str, normalize: bool):

    cm = cm.astype(np.float64)
    if normalize:
        row_sum = cm.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        cm = cm / row_sum

    fig = plt.figure(figsize=(9, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix" + (" (row-normalized)" if normalize else " (counts)"))
    plt.colorbar()

    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

    plt.ylabel("Ground Truth")
    plt.xlabel("Predicted")
    plt.tight_layout()
    fig.savefig(save_path, dpi=220)
    plt.close(fig)


def run_eval_and_save_cm(out_dir: str):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if EVAL_SPLIT == "val":

        _, val_loader = make_train_val_loaders(
            final_data_root=FINAL_DATA_ROOT,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            use_depth=USE_DEPTH,
            include_rgb_only=True,
            include_rgbd=True,
            split_json_path=SPLIT_JSON_PATH,
            save_split_json_path=None,
        )
        loader = val_loader
    elif EVAL_SPLIT == "test":
        loader = make_test_loader(
            final_data_root=FINAL_DATA_ROOT,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            use_depth=USE_DEPTH,
        )
    else:
        raise ValueError("EVAL_SPLIT must be 'val' or 'test'")

    # --- model ---
    model = GestureNet().to(device)
    ckpt = torch.load(CKPT_PATH, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    metrics, cm = evaluate_epoch(model, loader, device=device, num_classes=10)

    metrics_path = os.path.join(out_dir, f"eval_metrics_{EVAL_SPLIT}.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")

    np.save(os.path.join(out_dir, f"confusion_matrix_{EVAL_SPLIT}.npy"), cm)

    plot_confusion_matrix(
        cm, CLASS_NAMES,
        save_path=os.path.join(out_dir, f"confusion_matrix_{EVAL_SPLIT}_counts.png"),
        normalize=False
    )
    plot_confusion_matrix(
        cm, CLASS_NAMES,
        save_path=os.path.join(out_dir, f"confusion_matrix_{EVAL_SPLIT}_norm.png"),
        normalize=True
    )

    print(f"[Eval] Saved confusion matrix + metrics to {out_dir}")
    print("[Eval] Metrics:", metrics)


if __name__ == "__main__":

    rows = load_jsonl(LOG_PATH)
    plot_training_curves(rows, OUT_DIR)

    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    run_eval_and_save_cm(OUT_DIR)

    print("Done. Plots saved to:", OUT_DIR)