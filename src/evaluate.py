from __future__ import annotations
import numpy as np
import torch
from typing import Dict, Optional

from .utils import (
    bbox_iou_xyxy_norm,
    mask_iou_and_dice,
    confusion_matrix_update,
    macro_f1_from_confusion,
    accuracy_from_confusion,
)


@torch.no_grad()
def evaluate_epoch(
    model,
    loader,
    device: torch.device,
    num_classes: int = 10,
    save_vis_dir: Optional[str] = None,
    max_vis: int = 24,
) -> Dict[str, float]:
    model.eval()

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    bbox_ious = []
    bbox_acc05 = []

    seg_ious = []
    seg_dices = []

    vis_count = 0

    for (img, mask_gt, bbox_gt, y_gt, meta) in loader:
        img = img.to(device)
        mask_gt = mask_gt.to(device)       # [B,1,H,W]
        bbox_gt = bbox_gt.to(device)       # [B,4]
        y_gt = y_gt.to(device)             # [B]

        bbox_pred, cls_logits, mask_logits = model(img)

        # ---- classification ----
        y_pred = torch.argmax(cls_logits, dim=1)
        confusion_matrix_update(cm, y_gt.cpu().numpy(), y_pred.cpu().numpy(), num_classes=num_classes)

        # ---- bbox metrics ----
        bpred = bbox_pred.clamp(0, 1).cpu().numpy()
        bgt = bbox_gt.clamp(0, 1).cpu().numpy()
        for i in range(bpred.shape[0]):
            iou = bbox_iou_xyxy_norm(bpred[i], bgt[i])
            bbox_ious.append(iou)
            bbox_acc05.append(1.0 if iou >= 0.5 else 0.0)

        # ---- seg metrics ----
        mpred = (torch.sigmoid(mask_logits) > 0.5).to(torch.uint8).cpu().numpy()  # [B,1,H,W]
        mgt = (mask_gt > 0.5).to(torch.uint8).cpu().numpy()
        for i in range(mpred.shape[0]):
            iou, dice = mask_iou_and_dice(mpred[i, 0], mgt[i, 0])
            seg_ious.append(iou)
            seg_dices.append(dice)

    # reduce
    cls_acc = accuracy_from_confusion(cm)
    cls_macro_f1 = macro_f1_from_confusion(cm)

    metrics = {
        "cls_acc": float(cls_acc),
        "cls_macro_f1": float(cls_macro_f1),
        "bbox_mean_iou": float(np.mean(bbox_ious) if len(bbox_ious) else 0.0),
        "bbox_acc_iou_0.5": float(np.mean(bbox_acc05) if len(bbox_acc05) else 0.0),
        "seg_mean_iou": float(np.mean(seg_ious) if len(seg_ious) else 0.0),
        "seg_dice": float(np.mean(seg_dices) if len(seg_dices) else 0.0),
    }
    return metrics, cm