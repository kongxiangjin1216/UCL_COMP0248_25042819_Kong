import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleBackbone(nn.Module):

    def __init__(self, in_channels: int = 3):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # /2

            # extra conv (Scheme A)
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # /4

            # extra conv (Scheme A)
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # /8

            # extra conv (Scheme A)
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x


# class BBoxHead(nn.Module):
#     def __init__(self, in_channels: int = 128):
#         super().__init__()
#         self.pool = nn.AdaptiveAvgPool2d(1)
#         self.mlp = nn.Sequential(
#             nn.Linear(in_channels, 128),
#             nn.ReLU(inplace=True),
#             nn.Linear(128, 4),
#         )
#
#     def forward(self, feat: torch.Tensor) -> torch.Tensor:
#         if feat.dim() == 4:
#             x = self.pool(feat).flatten(1)  # [B,C]
#         elif feat.dim() == 2:
#             x = feat
#         else:
#             raise ValueError(f"BBoxHead expected feat dim 2 or 4, got {feat.dim()}")
#
#         bbox = self.mlp(x)
#         bbox = torch.sigmoid(bbox)  # keep in [0,1]
#         return bbox

class BBoxHead(nn.Module):

    def __init__(self, in_channels=128, hidden_channels=128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 4, kernel_size=1),  # (cx,cy,w,h) logits map
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:

        m = self.head(feat)              # [B,4,Hf,Wf]
        m = m.mean(dim=(2, 3))           # global average over spatial dims -> [B,4]
        cxcywh = torch.sigmoid(m)        # normalize to [0,1]
        return cxcywh


class ClassificationHead(nn.Module):

    def __init__(self, in_channels: int = 128, num_classes: int = 10):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.dim() == 4:
            x = self.pool(feat).flatten(1)  # [B,C]
        elif feat.dim() == 2:
            x = feat
        else:
            raise ValueError(f"ClassificationHead expected feat dim 2 or 4, got {feat.dim()}")

        logits = self.mlp(x)
        return logits


class MaskHead(nn.Module):

    def __init__(self, in_channels: int = 128):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(in_channels, 64, kernel_size=2, stride=2),  # x2
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),           # x4
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),           # x8
            nn.ReLU(inplace=True),

            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.decoder(feat)


class GestureNet(nn.Module):

    def __init__(self, in_channels: int = 3, num_classes: int = 10, eps: float = 1e-6):
        super().__init__()
        self.backbone = SimpleBackbone(in_channels=in_channels)
        self.bbox_head = BBoxHead(in_channels=128, hidden_channels=128)
        self.cls_head = ClassificationHead(in_channels=128, num_classes=num_classes)
        self.mask_head = MaskHead(in_channels=128)
        self.eps = eps

    @staticmethod
    def _enforce_bbox_order(bbox: torch.Tensor) -> torch.Tensor:

        x1 = torch.minimum(bbox[:, 0], bbox[:, 2])
        y1 = torch.minimum(bbox[:, 1], bbox[:, 3])
        x2 = torch.maximum(bbox[:, 0], bbox[:, 2])
        y2 = torch.maximum(bbox[:, 1], bbox[:, 3])
        return torch.stack([x1, y1, x2, y2], dim=1)

    def _mask_guided_pool(self, feat: torch.Tensor, mask_logits_fullres: torch.Tensor) -> torch.Tensor:
        B, C, Hf, Wf = feat.shape
        mask_prob = torch.sigmoid(mask_logits_fullres)
        mask_ds = F.interpolate(mask_prob, size=(Hf, Wf), mode="bilinear", align_corners=False)  # [B,1,Hf,Wf]
        mask_ds = mask_ds.detach()

        w = mask_ds  # [B,1,Hf,Wf]
        feat_w = feat * w  # broadcast over C

        num = feat_w.sum(dim=(2, 3))                 # [B,C]
        den = w.sum(dim=(2, 3)).clamp_min(self.eps)  # [B,1]
        pooled = num / den                           # [B,C] (broadcast den)

        return pooled

    @staticmethod
    def _cxcywh_to_xyxy(cxcywh: torch.Tensor) -> torch.Tensor:

        cx, cy, w, h = cxcywh[:, 0], cxcywh[:, 1], cxcywh[:, 2], cxcywh[:, 3]
        x1 = cx - 0.5 * w
        y1 = cy - 0.5 * h
        x2 = cx + 0.5 * w
        y2 = cy + 0.5 * h

        x1 = x1.clamp(0.0, 1.0)
        y1 = y1.clamp(0.0, 1.0)
        x2 = x2.clamp(0.0, 1.0)
        y2 = y2.clamp(0.0, 1.0)

        x_left = torch.minimum(x1, x2)
        x_right = torch.maximum(x1, x2)
        y_top = torch.minimum(y1, y2)
        y_bottom = torch.maximum(y1, y2)

        return torch.stack([x_left, y_top, x_right, y_bottom], dim=1)

    def forward(self, x: torch.Tensor):

        B, C, H, W = x.shape

        # shared encoder
        feat = self.backbone(x)
        # mask branch first (so cls/bbox can use it)
        mask_logits = self.mask_head(feat)
        if mask_logits.shape[-2:] != (H, W):
            mask_logits = F.interpolate(mask_logits, size=(H, W), mode="bilinear", align_corners=False)

        pooled_feat = self._mask_guided_pool(feat, mask_logits)  # [B,128]

        cls_logits = self.cls_head(pooled_feat)
        bbox_cxcywh = self.bbox_head(feat)
        bbox = self._cxcywh_to_xyxy(bbox_cxcywh)
        bbox = self._enforce_bbox_order(bbox)

        return bbox, cls_logits, mask_logits