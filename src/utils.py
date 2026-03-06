from __future__ import annotations
import os
import numpy as np
from PIL import Image


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def bbox_iou_xyxy_norm(a: np.ndarray, b: np.ndarray, eps: float = 1e-9) -> float:

    ax1, ay1, ax2, ay2 = a.tolist()
    bx1, by1, bx2, by2 = b.tolist()

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / (union + eps))


def mask_iou_and_dice(pred01: np.ndarray, gt01: np.ndarray, eps: float = 1e-9):

    pred = pred01.astype(bool)
    gt = gt01.astype(bool)

    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    iou = inter / (union + eps)

    dice = (2 * inter) / (pred.sum() + gt.sum() + eps)
    return float(iou), float(dice)


def confusion_matrix_update(cm: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10):

    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1


def macro_f1_from_confusion(cm: np.ndarray, eps: float = 1e-9) -> float:

    K = cm.shape[0]
    f1s = []
    for k in range(K):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        f1s.append(f1)
    return float(np.mean(f1s))


def accuracy_from_confusion(cm: np.ndarray, eps: float = 1e-9) -> float:
    return float(np.trace(cm) / (cm.sum() + eps))


def save_confusion_matrix_image(cm: np.ndarray, save_path: str):

    cm_norm = cm.astype(np.float32)
    if cm_norm.max() > 0:
        cm_norm = cm_norm / cm_norm.max()
    img = (cm_norm * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(img).save(save_path)


def overlay_and_save(rgb01: np.ndarray, mask01: np.ndarray, bbox_xyxy_norm: np.ndarray, save_path: str):

    img = (rgb01 * 255).clip(0, 255).astype(np.uint8).copy()
    H, W, _ = img.shape

    # overlay mask in green
    m = mask01.astype(bool)
    img[m, 1] = np.maximum(img[m, 1], 180)

    # bbox in red
    x1 = int(bbox_xyxy_norm[0] * W)
    y1 = int(bbox_xyxy_norm[1] * H)
    x2 = int(bbox_xyxy_norm[2] * W)
    y2 = int(bbox_xyxy_norm[3] * H)

    x1 = int(np.clip(x1, 0, W - 1))
    x2 = int(np.clip(x2, 0, W))
    y1 = int(np.clip(y1, 0, H - 1))
    y2 = int(np.clip(y2, 0, H))

    t = 2
    img[y1:y1 + t, x1:x2, 0] = 255
    img[y2 - t:y2, x1:x2, 0] = 255
    img[y1:y2, x1:x1 + t, 0] = 255
    img[y1:y2, x2 - t:x2, 0] = 255

    Image.fromarray(img).save(save_path)