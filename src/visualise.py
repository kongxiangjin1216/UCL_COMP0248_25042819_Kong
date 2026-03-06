# src/visualise.py
import os
import random
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.model import GestureNet


CLASS_NAMES = [
    "call", "dislike", "like", "ok", "one",
    "palm", "peace", "rock", "stop", "three"
]


def bbox_iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:

    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]

    inter_x1 = torch.maximum(ax1, bx1)
    inter_y1 = torch.maximum(ay1, by1)
    inter_x2 = torch.minimum(ax2, bx2)
    inter_y2 = torch.minimum(ay2, by2)

    inter_w = torch.clamp(inter_x2 - inter_x1, min=0.0)
    inter_h = torch.clamp(inter_y2 - inter_y1, min=0.0)
    inter = inter_w * inter_h

    area_a = torch.clamp(ax2 - ax1, min=0.0) * torch.clamp(ay2 - ay1, min=0.0)
    area_b = torch.clamp(bx2 - bx1, min=0.0) * torch.clamp(by2 - by1, min=0.0)

    union = torch.clamp(area_a + area_b - inter, min=1e-6)
    return inter / union


def _ensure(dirpath: str):
    os.makedirs(dirpath, exist_ok=True)


def _get_font():
    try:
        return ImageFont.truetype("arial.ttf", 18)
    except Exception:
        try:
            return ImageFont.truetype("DejaVuSans.ttf", 18)
        except Exception:
            return ImageFont.load_default()


def _draw_overlay_with_label(
    rgb01: np.ndarray,
    mask01: np.ndarray,
    bbox_xyxy_norm: np.ndarray,
    class_id: int,
    save_path: str,
    score_text: Optional[str] = None,
):

    rgb01 = np.clip(rgb01, 0.0, 1.0)
    img = (rgb01 * 255.0).astype(np.uint8)
    H, W = img.shape[:2]

    # --- overlay mask ---
    mask = (mask01 > 0).astype(np.uint8)
    if mask.any():
        green = np.zeros_like(img, dtype=np.uint8)
        green[..., 1] = 255
        alpha = 0.35

        mask3 = np.repeat(mask[:, :, None], 3, axis=2).astype(bool)

        blended = (
            (1.0 - alpha) * img.astype(np.float32)
            + alpha * green.astype(np.float32)
        ).astype(np.uint8)

        img = np.where(mask3, blended, img)

    pil_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pil_img)
    font = _get_font()

    # --- draw bbox ---
    x1, y1, x2, y2 = bbox_xyxy_norm.astype(np.float32).tolist()
    x1 = int(round(np.clip(x1, 0.0, 1.0) * (W - 1)))
    y1 = int(round(np.clip(y1, 0.0, 1.0) * (H - 1)))
    x2 = int(round(np.clip(x2, 0.0, 1.0) * (W - 1)))
    y2 = int(round(np.clip(y2, 0.0, 1.0) * (H - 1)))

    # safety
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)

    box_color = (255, 0, 0)
    text_bg_color = (255, 0, 0)
    text_color = (255, 255, 255)

    draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)

    # --- label text ---
    cls_name = CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else f"cls{class_id}"
    label = cls_name if score_text is None else f"{cls_name} {score_text}"

    try:
        text_bbox = draw.textbbox((0, 0), label, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
    except Exception:
        tw, th = draw.textsize(label, font=font)

    pad_x = 6
    pad_y = 3

    tx1 = x1
    ty2 = y1
    ty1 = max(0, ty2 - th - 2 * pad_y)
    tx2 = min(W - 1, tx1 + tw + 2 * pad_x)

    # if no room above, place inside top-left of box
    if ty2 - ty1 < th + 2 * pad_y:
        ty1 = y1
        ty2 = min(H - 1, y1 + th + 2 * pad_y)

    draw.rectangle([tx1, ty1, tx2, ty2], fill=text_bg_color)
    draw.text((tx1 + pad_x, ty1 + pad_y), label, fill=text_color, font=font)

    pil_img.save(save_path)


@torch.no_grad()
def export_overlays(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    out_dir: str,
    split_name: str,
    max_images: int = 60,
    seed: int = 0,
):

    _ensure(out_dir)
    model.eval()

    rng = random.Random(seed)
    saved = 0

    for batch in loader:
        # batch keys are from your dataloader: img, mask, bbox, label
        if isinstance(batch, dict):
            imgs = batch["img"].to(device)
            masks_gt = batch["mask"].to(device)
            bboxes_gt = batch["bbox"].to(device)
            labels_gt = batch["label"].to(device)
        else:
            imgs = batch[0].to(device)
            masks_gt = batch[1].to(device)
            bboxes_gt = batch[2].to(device)
            labels_gt = batch[3].to(device)

        out = model(imgs)

        if isinstance(out, dict):
            bboxes_pr = out["bbox"]
            seg_logits = out["seg"]
            cls_logits = out["cls"]
        else:
            bboxes_pr, cls_logits, seg_logits = out

        # preds
        masks_pr = (torch.sigmoid(seg_logits) > 0.5).float()
        labels_pr = torch.argmax(cls_logits, dim=1)

        B = imgs.shape[0]
        idxs = list(range(B))
        rng.shuffle(idxs)

        for i in idxs:
            if saved >= max_images:
                return

            # squeeze mask to (H,W)
            mg = masks_gt[i]
            if mg.ndim == 3:
                mg = mg[0]
            mp = masks_pr[i, 0]

            bg = bboxes_gt[i].tolist()
            bp = bboxes_pr[i].tolist()

            iou = float(bbox_iou_xyxy(
                torch.tensor(bg, device=device).view(1, 4),
                torch.tensor(bp, device=device).view(1, 4)
            ).item())

            gt_lab = int(labels_gt[i].item())
            pr_lab = int(labels_pr[i].item())

            # informative stem
            stem = f"{split_name}_{saved:04d}_gt{gt_lab}_pr{pr_lab}_iou{iou:.2f}"

            img = imgs[i].detach().cpu()

            if img.ndim == 3:
                img = img.permute(1, 2, 0)

            img_np = img.numpy()
            if img_np.max() > 1.5:
                img_np = img_np / 255.0
            img_np = np.clip(img_np, 0.0, 1.0).astype(np.float32)

            mg_np = (mg.detach().cpu().numpy() > 0.5).astype(np.uint8)
            mp_np = (mp.detach().cpu().numpy() > 0.5).astype(np.uint8)

            bg_norm = np.clip(np.array(bg, dtype=np.float32), 0.0, 1.0)
            bp_norm = np.clip(np.array(bp, dtype=np.float32), 0.0, 1.0)

            _draw_overlay_with_label(
                rgb01=img_np,
                mask01=mg_np,
                bbox_xyxy_norm=bg_norm,
                class_id=gt_lab,
                save_path=os.path.join(out_dir, stem + "_GT.png"),
            )

            _draw_overlay_with_label(
                rgb01=img_np,
                mask01=mp_np,
                bbox_xyxy_norm=bp_norm,
                class_id=pr_lab,
                save_path=os.path.join(out_dir, stem + "_PR.png"),
            )

            saved += 1


def load_model_from_ckpt(ckpt_path: str, use_depth: bool, device: torch.device) -> torch.nn.Module:
    in_channels = 4 if use_depth else 3
    model = GestureNet(in_channels=in_channels, num_classes=10)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model