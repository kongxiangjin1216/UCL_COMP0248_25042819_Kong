import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss_from_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:

    probs = torch.sigmoid(logits)
    probs = probs.view(probs.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    inter = (probs * targets).sum(dim=1)
    union = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2.0 * inter + eps) / (union + eps)
    return 1.0 - dice.mean()


class MultiTaskLoss(nn.Module):

    def __init__(
        self,
        w_cls: float = 1.0,
        w_box: float = 1.0,
        w_seg: float = 1.0,
        w_dice: float = 1.0,
    ):
        super().__init__()
        self.w_cls = w_cls
        self.w_box = w_box
        self.w_seg = w_seg
        self.w_dice = w_dice

        self.ce = nn.CrossEntropyLoss()
        self.box = nn.SmoothL1Loss()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, bbox_pred, cls_logits, mask_logits, bbox_gt, cls_gt, mask_gt):
        # cls
        loss_cls = self.ce(cls_logits, cls_gt)

        # bbox
        loss_box = self.box(bbox_pred, bbox_gt)

        # seg
        loss_bce = self.bce(mask_logits, mask_gt)
        loss_dice = dice_loss_from_logits(mask_logits, mask_gt)
        loss_seg = loss_bce + self.w_dice * loss_dice

        total = self.w_cls * loss_cls + self.w_box * loss_box + self.w_seg * loss_seg

        losses = {
            "total": total,
            "cls": loss_cls.detach(),
            "box": loss_box.detach(),
            "seg": loss_seg.detach(),
            "seg_bce": loss_bce.detach(),
            "seg_dice": loss_dice.detach(),
        }
        return total, losses