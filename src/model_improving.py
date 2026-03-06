import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleBackbone(nn.Module):

    def __init__(self, in_channels: int = 3):
        super().__init__()

        self.stage1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # /2

            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.stage2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # /4

            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        self.stage3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # /8

            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x


class BBoxHead(nn.Module):

    def __init__(self, in_channels: int = 256, hidden_dim: int = 256, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

        # geom features: [cx, cy, std_x, std_y, area, mean_prob]
        geom_dim = 6

        self.mlp = nn.Sequential(
            nn.Linear(in_channels + geom_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4),
        )

    def _mask_geometry(self, mask_logits_fullres: torch.Tensor) -> torch.Tensor:
        B, _, H, W = mask_logits_fullres.shape
        mask_prob = torch.sigmoid(mask_logits_fullres).detach()  # stable: bbox grads do not flow into seg branch

        ys = torch.linspace(
            0.0, 1.0, H, device=mask_logits_fullres.device, dtype=mask_logits_fullres.dtype
        ).view(1, 1, H, 1)
        xs = torch.linspace(
            0.0, 1.0, W, device=mask_logits_fullres.device, dtype=mask_logits_fullres.dtype
        ).view(1, 1, 1, W)

        mass = mask_prob.sum(dim=(2, 3), keepdim=True).clamp_min(self.eps)  # [B,1,1,1]

        cx = (mask_prob * xs).sum(dim=(2, 3), keepdim=True) / mass  # [B,1,1,1]
        cy = (mask_prob * ys).sum(dim=(2, 3), keepdim=True) / mass  # [B,1,1,1]

        var_x = (mask_prob * (xs - cx) ** 2).sum(dim=(2, 3), keepdim=True) / mass
        var_y = (mask_prob * (ys - cy) ** 2).sum(dim=(2, 3), keepdim=True) / mass

        std_x = torch.sqrt(var_x.clamp_min(self.eps))
        std_y = torch.sqrt(var_y.clamp_min(self.eps))

        area = (mass / float(H * W)).view(B, 1)                     # [B,1]
        mean_prob = mask_prob.mean(dim=(2, 3))                      # [B,1]

        cx_flat = cx.view(B, 1)
        cy_flat = cy.view(B, 1)
        std_x_flat = std_x.view(B, 1)
        std_y_flat = std_y.view(B, 1)

        geom = torch.cat(
            [cx_flat, cy_flat, std_x_flat, std_y_flat, area, mean_prob],
            dim=1
        )  # [B,6]

        base_w = (4.0 * std_x_flat).clamp(1e-4, 1.0)
        base_h = (4.0 * std_y_flat).clamp(1e-4, 1.0)

        base_cxcywh = torch.cat(
            [cx_flat.clamp(0.0, 1.0),
             cy_flat.clamp(0.0, 1.0),
             base_w,
             base_h],
            dim=1
        )  # [B,4]

        return geom, base_cxcywh

    def forward(self, pooled_feat: torch.Tensor, mask_logits_fullres: torch.Tensor) -> torch.Tensor:
        geom, base_cxcywh = self._mask_geometry(mask_logits_fullres)  # [B,6], [B,4]

        x = torch.cat([pooled_feat, geom], dim=1)  # [B,C+6]
        delta = self.mlp(x)                        # [B,4]

        # residual refinement around the mask-derived prior
        delta_center = 0.25 * torch.tanh(delta[:, 0:2])      # bounded shift
        delta_scale = 1.0 + 0.5 * torch.tanh(delta[:, 2:4])  # bounded multiplicative scale

        cxcy = (base_cxcywh[:, 0:2] + delta_center).clamp(0.0, 1.0)
        wh = (base_cxcywh[:, 2:4] * delta_scale).clamp(1e-4, 1.0)

        bbox_cxcywh = torch.cat([cxcy, wh], dim=1)
        return bbox_cxcywh


class ClassificationHead(nn.Module):
    def __init__(self, in_channels: int = 256, num_classes: int = 10):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.dim() == 4:
            x = self.pool(feat).flatten(1)
        elif feat.dim() == 2:
            x = feat
        else:
            raise ValueError(f"ClassificationHead expected feat dim 2 or 4, got {feat.dim()}")

        logits = self.mlp(x)
        return logits


class MaskHead(nn.Module):
    def __init__(self, in_channels: int = 256):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(in_channels, 128, kernel_size=2, stride=2),  # x2
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),           # x4
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),            # x8
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.decoder(feat)


class GestureNet(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 10, eps: float = 1e-6):
        super().__init__()
        self.backbone = SimpleBackbone(in_channels=in_channels)
        self.bbox_head = BBoxHead(in_channels=256, hidden_dim=256, eps=eps)
        self.cls_head = ClassificationHead(in_channels=256, num_classes=num_classes)
        self.mask_head = MaskHead(in_channels=256)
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
        mask_ds = F.interpolate(mask_prob, size=(Hf, Wf), mode="bilinear", align_corners=False)

        # keep same stability choice as baseline
        mask_ds = mask_ds.detach()

        w = mask_ds
        feat_w = feat * w

        num = feat_w.sum(dim=(2, 3))                 # [B,C]
        den = w.sum(dim=(2, 3)).clamp_min(self.eps)  # [B,1]
        pooled = num / den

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

        feat = self.backbone(x)  # [B,256,H/8,W/8]

        mask_logits = self.mask_head(feat)
        if mask_logits.shape[-2:] != (H, W):
            mask_logits = F.interpolate(mask_logits, size=(H, W), mode="bilinear", align_corners=False)

        pooled_feat = self._mask_guided_pool(feat, mask_logits)  # [B,256]

        cls_logits = self.cls_head(pooled_feat)                  # [B,10]
        bbox_cxcywh = self.bbox_head(pooled_feat, mask_logits)  # [B,4]
        bbox = self._cxcywh_to_xyxy(bbox_cxcywh)                # [B,4]
        bbox = self._enforce_bbox_order(bbox)

        return bbox, cls_logits, mask_logits