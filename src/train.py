# src/train.py
from __future__ import annotations

import os
import time
import json


import torch

from src.evaluate import evaluate_epoch
from src.utils import ensure_dir, save_confusion_matrix_image

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


def train_baseline(
    model,
    train_loader,
    val_loader,
    device: torch.device,
    criterion,
    optimizer,
    epochs: int = 30,
    out_dir: str = "outputs",
    run_name: str = "baseline_rgb",
    num_classes: int = 10,
    print_every: int = 50,
    save_best_on: str = "seg_mean_iou",
    use_amp: bool = False,
    early_stop_patience: int = 3,
    early_stop_min_delta: float = 1e-4,
):

    ensure_dir(out_dir)
    model_dir = os.path.join(out_dir, "models")
    fig_dir = os.path.join(out_dir, "figures", run_name)
    log_dir = os.path.join(out_dir, "logs")
    ensure_dir(model_dir)
    ensure_dir(fig_dir)
    ensure_dir(log_dir)

    log_path = os.path.join(log_dir, f"{run_name}.jsonl")
    best_path = os.path.join(model_dir, f"{run_name}_best.pt")
    last_path = os.path.join(model_dir, f"{run_name}_last.pt")

    # GPU setup
    model.to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    best_score = -1e9
    best_loss = float("inf")
    global_step = 0
    epochs_no_improve = 0
    epochs_no_loss_decrease = 0

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()

        run_total = 0.0
        run_cls = 0.0
        run_box = 0.0
        run_seg = 0.0
        n_batches = 0

        iterator = train_loader
        if tqdm is not None:
            iterator = tqdm(train_loader, desc=f"Train {epoch}/{epochs}", leave=False)

        for batch_idx, (img, mask_gt, bbox_gt, y_gt, meta) in enumerate(iterator, start=1):
            img = img.to(device, non_blocking=True)
            mask_gt = mask_gt.to(device, non_blocking=True)
            bbox_gt = bbox_gt.to(device, non_blocking=True)
            y_gt = y_gt.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
                bbox_pred, cls_logits, mask_logits = model(img)
                loss, loss_parts = criterion(
                    bbox_pred=bbox_pred,
                    cls_logits=cls_logits,
                    mask_logits=mask_logits,
                    bbox_gt=bbox_gt,
                    cls_gt=y_gt,
                    mask_gt=mask_gt,
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            run_total += float(loss.item())
            run_cls += float(loss_parts["cls"].item())
            run_box += float(loss_parts["box"].item())
            run_seg += float(loss_parts["seg"].item())
            n_batches += 1
            global_step += 1

            if tqdm is not None:
                iterator.set_postfix({
                    "loss": f"{run_total/n_batches:.3f}",
                    "cls": f"{run_cls/n_batches:.3f}",
                    "box": f"{run_box/n_batches:.3f}",
                    "seg": f"{run_seg/n_batches:.3f}",
                })
            else:
                if (batch_idx % print_every) == 0:
                    print(
                        f"[Epoch {epoch:03d}/{epochs}] step {batch_idx:04d} "
                        f"loss={run_total/n_batches:.4f} "
                        f"(cls={run_cls/n_batches:.4f}, box={run_box/n_batches:.4f}, seg={run_seg/n_batches:.4f})"
                    )

        train_loss = run_total / max(1, n_batches)

        val_metrics, val_cm = evaluate_epoch(model, val_loader, device=device, num_classes=num_classes)

        cm_path = os.path.join(fig_dir, f"cm_epoch_{epoch:03d}.png")
        save_confusion_matrix_image(val_cm, cm_path)

        epoch_log = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_loss,
            **{f"val_{k}": float(v) for k, v in val_metrics.items()},
            "time_sec": float(time.time() - t0),
            "use_amp": bool(use_amp),
            "device": str(device),
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(epoch_log) + "\n")

        print(
            f"[Epoch {epoch:03d}] train_loss={train_loss:.4f} | "
            f"val_cls_acc={val_metrics['cls_acc']:.4f} "
            f"val_macro_f1={val_metrics['cls_macro_f1']:.4f} | "
            f"val_bbox_iou={val_metrics['bbox_mean_iou']:.4f} "
            f"val_bbox_acc@0.5={val_metrics['bbox_acc_iou_0.5']:.4f} | "
            f"val_seg_iou={val_metrics['seg_mean_iou']:.4f} "
            f"val_dice={val_metrics['seg_dice']:.4f}"
        )

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "run_name": run_name,
            },
            last_path
        )

        score = float(val_metrics.get(save_best_on, 0.0))
        improved = score > (best_score + early_stop_min_delta)
        if improved:
            best_score = score
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "run_name": run_name,
                    "best_on": save_best_on,
                },
                best_path
            )
            print(f"  -> Saved BEST checkpoint ({save_best_on}={score:.4f}) to {best_path}")

        loss_improved = train_loss < (best_loss - early_stop_min_delta)
        if loss_improved:
            best_loss = train_loss
            epochs_no_loss_decrease = 0
        else:
            epochs_no_loss_decrease += 1
            if early_stop_patience > 0 and epochs_no_loss_decrease >= early_stop_patience:
                print(
                    f"Early stopping: train_loss did not decrease for {early_stop_patience} consecutive epoch(s). "
                    f"Best train_loss={best_loss:.4f}"
                )
                break

    print("Training done.")
    print(f"Best {save_best_on} = {best_score:.4f}")
    return best_path