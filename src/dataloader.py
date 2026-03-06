from __future__ import annotations

import os
import re
import json
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Iterable

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

from src.dataset_split import (
    make_subject_level_split,
    split_samples_by_clip_id,
    save_split_json,
    load_split_json,
)


_GESTURE_RE = re.compile(r"^G(\d{2})_")

def gesture_to_label(gesture_dirname: str) -> int:

    m = _GESTURE_RE.match(gesture_dirname)
    if not m:
        raise ValueError(f"Unrecognized gesture folder name: {gesture_dirname}")
    idx = int(m.group(1))
    if not (1 <= idx <= 10):
        raise ValueError(f"Gesture index out of range in folder: {gesture_dirname}")
    return idx - 1

def load_png_rgb(path: str) -> np.ndarray:

    img = Image.open(path).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr

def load_png_mask(path: str) -> np.ndarray:
    img = Image.open(path).convert("L")
    arr = np.asarray(img)
    mask = (arr > 0).astype(np.uint8)
    return mask

def load_png_depth(path: str) -> np.ndarray:

    img = Image.open(path)
    arr = np.asarray(img).astype(np.float32)
    return arr

def load_npy_depth(path: str) -> np.ndarray:

    arr = np.load(path).astype(np.float32)
    return arr

def safe_makedirs(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def resize_rgb(rgb: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:

    img = Image.fromarray((rgb * 255.0).clip(0, 255).astype(np.uint8))
    img = img.resize((out_hw[1], out_hw[0]), resample=Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr

def resize_mask(mask: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
    img = Image.fromarray((mask * 255).astype(np.uint8))
    img = img.resize((out_hw[1], out_hw[0]), resample=Image.NEAREST)
    arr = (np.asarray(img) > 0).astype(np.uint8)
    return arr

def resize_depth(depth: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:

    img = Image.fromarray(depth.astype(np.float32), mode="F")
    img = img.resize((out_hw[1], out_hw[0]), resample=Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32)
    return arr


def bbox_from_mask(mask01: np.ndarray, margin: int = 0) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask01 > 0)
    if len(xs) == 0:
        return None
    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1
    if margin > 0:
        H, W = mask01.shape
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(W, x2 + margin)
        y2 = min(H, y2 + margin)
    return (x1, y1, x2, y2)

def bbox_normalize(bbox_xyxy: Tuple[int, int, int, int], H: int, W: int) -> np.ndarray:
    x1, y1, x2, y2 = bbox_xyxy
    # normalize to [0,1]
    return np.array([x1 / W, y1 / H, x2 / W, y2 / H], dtype=np.float32)


def normalize_depth(depth: np.ndarray, max_depth_clip: Optional[float] = None) -> np.ndarray:

    d = depth.copy()
    d[~np.isfinite(d)] = 0.0
    d[d < 0] = 0.0
    if max_depth_clip is None:
        maxv = float(d.max()) if d.size > 0 else 1.0
    else:
        maxv = float(max_depth_clip)
        d = np.clip(d, 0.0, maxv)
    if maxv < 1e-6:
        return np.zeros_like(d, dtype=np.float32)
    return (d / maxv).astype(np.float32)



@dataclass(frozen=True)
class Sample:
    rgb_path: str
    mask_path: str
    depth_path: Optional[str]
    label: int
    clip_id: str
    frame_id: str
    source: str



def _list_pngs(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    files = [f for f in os.listdir(folder) if f.lower().endswith(".png")]
    files.sort()
    return files

def _guess_depth_path(clip_dir: str, frame_png_name: str) -> Optional[str]:

    frame_stem = os.path.splitext(frame_png_name)[0]
    cand_png = os.path.join(clip_dir, "depth", f"{frame_stem}.png")
    if os.path.isfile(cand_png):
        return cand_png
    cand_npy = os.path.join(clip_dir, "depth_raw", f"{frame_stem}.npy")
    if os.path.isfile(cand_npy):
        return cand_npy
    return None

def build_samples_trainval(
    final_data_root: str,
    include_rgb_only: bool = True,
    include_rgbd: bool = True,
    use_depth: bool = False,
) -> List[Sample]:

    base = os.path.join(final_data_root, "Training and Validation data")
    samples: List[Sample] = []

    if include_rgb_only:
        rgb_only_root = os.path.join(base, "RGB_annotations_only", "rgb_only")
        if os.path.isdir(rgb_only_root):
            for student in sorted(os.listdir(rgb_only_root)):
                student_dir = os.path.join(rgb_only_root, student)
                if not os.path.isdir(student_dir):
                    continue
                for gesture in sorted(os.listdir(student_dir)):
                    gesture_dir = os.path.join(student_dir, gesture)
                    if not os.path.isdir(gesture_dir):
                        continue
                    label = gesture_to_label(gesture)
                    for clip in sorted(os.listdir(gesture_dir)):
                        clip_dir = os.path.join(gesture_dir, clip)
                        ann_dir = os.path.join(clip_dir, "annotation")
                        rgb_dir = os.path.join(clip_dir, "rgb")
                        if not os.path.isdir(ann_dir) or not os.path.isdir(rgb_dir):
                            continue
                        for ann_png in _list_pngs(ann_dir):
                            # use annotation filenames as keys
                            rgb_path = os.path.join(rgb_dir, ann_png)
                            mask_path = os.path.join(ann_dir, ann_png)
                            if not os.path.isfile(rgb_path):
                                continue
                            frame_id = os.path.splitext(ann_png)[0]
                            clip_id = f"rgb_only/{student}/{gesture}/{clip}"
                            depth_path = None  # none for rgb_only
                            if use_depth:
                                # if user requests depth, skip rgb-only samples
                                continue
                            samples.append(Sample(
                                rgb_path=rgb_path,
                                mask_path=mask_path,
                                depth_path=depth_path,
                                label=label,
                                clip_id=clip_id,
                                frame_id=frame_id,
                                source="rgb_only",
                            ))

    if include_rgbd:
        rgbd_root = os.path.join(base, "rgb_depth_annotations")
        if os.path.isdir(rgbd_root):
            for student in sorted(os.listdir(rgbd_root)):
                student_dir = os.path.join(rgbd_root, student)
                if not os.path.isdir(student_dir):
                    continue
                for gesture in sorted(os.listdir(student_dir)):
                    gesture_dir = os.path.join(student_dir, gesture)
                    if not os.path.isdir(gesture_dir):
                        continue
                    label = gesture_to_label(gesture)
                    for clip in sorted(os.listdir(gesture_dir)):
                        clip_dir = os.path.join(gesture_dir, clip)
                        ann_dir = os.path.join(clip_dir, "annotation")
                        rgb_dir = os.path.join(clip_dir, "rgb")
                        if not os.path.isdir(ann_dir) or not os.path.isdir(rgb_dir):
                            continue
                        for ann_png in _list_pngs(ann_dir):
                            rgb_path = os.path.join(rgb_dir, ann_png)
                            mask_path = os.path.join(ann_dir, ann_png)
                            if not os.path.isfile(rgb_path):
                                continue
                            depth_path = _guess_depth_path(clip_dir, ann_png)
                            if use_depth and depth_path is None:
                                continue
                            frame_id = os.path.splitext(ann_png)[0]
                            clip_id = f"rgbd/{student}/{gesture}/{clip}"
                            samples.append(Sample(
                                rgb_path=rgb_path,
                                mask_path=mask_path,
                                depth_path=depth_path,
                                label=label,
                                clip_id=clip_id,
                                frame_id=frame_id,
                                source="rgbd",
                            ))

    return samples

def build_samples_test(
    final_data_root: str,
    use_depth: bool = True,
) -> List[Sample]:

    base = os.path.join(final_data_root, "Test data")
    samples: List[Sample] = []
    for gesture in sorted(os.listdir(base)):
        gesture_dir = os.path.join(base, gesture)
        if not os.path.isdir(gesture_dir):
            continue
        label = gesture_to_label(gesture)
        for clip in sorted(os.listdir(gesture_dir)):
            clip_dir = os.path.join(gesture_dir, clip)
            ann_dir = os.path.join(clip_dir, "annotation")
            rgb_dir = os.path.join(clip_dir, "rgb")
            if not os.path.isdir(ann_dir) or not os.path.isdir(rgb_dir):
                continue
            for ann_png in _list_pngs(ann_dir):
                rgb_path = os.path.join(rgb_dir, ann_png)
                mask_path = os.path.join(ann_dir, ann_png)
                if not os.path.isfile(rgb_path):
                    continue
                depth_path = _guess_depth_path(clip_dir, ann_png)
                if use_depth and depth_path is None:
                    # test should have depth; but be safe
                    continue
                frame_id = os.path.splitext(ann_png)[0]
                clip_id = f"test/{gesture}/{clip}"
                samples.append(Sample(
                    rgb_path=rgb_path,
                    mask_path=mask_path,
                    depth_path=depth_path,
                    label=label,
                    clip_id=clip_id,
                    frame_id=frame_id,
                    source="test",
                ))
    return samples


def group_split_by_clip_id(
    samples: List[Sample],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Sample], List[Sample]]:

    groups: Dict[str, List[Sample]] = {}
    for s in samples:
        groups.setdefault(s.clip_id, []).append(s)

    clip_ids = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(clip_ids)

    n_val = int(round(len(clip_ids) * val_ratio))
    val_ids = set(clip_ids[:n_val])
    train_ids = set(clip_ids[n_val:])

    train_samples: List[Sample] = []
    val_samples: List[Sample] = []
    for cid, items in groups.items():
        if cid in val_ids:
            val_samples.extend(items)
        else:
            train_samples.extend(items)

    return train_samples, val_samples


class GestureMultiTaskDataset(Dataset):

    def __init__(
        self,
        samples: List[Sample],
        use_depth: bool = False,
        out_hw: Tuple[int, int] = (256, 256),
        bbox_margin: int = 2,
        depth_clip: Optional[float] = None,
    ):
        self.samples = samples
        self.use_depth = use_depth
        self.out_hw = out_hw
        self.bbox_margin = bbox_margin
        self.depth_clip = depth_clip

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]

        rgb = load_png_rgb(s.rgb_path)
        mask01 = load_png_mask(s.mask_path)

        H0, W0 = mask01.shape
        bbox_xyxy = bbox_from_mask(mask01, margin=self.bbox_margin)
        if bbox_xyxy is None:
            bbox_xyxy = (0, 0, W0, H0)
        bbox = bbox_normalize(bbox_xyxy, H0, W0)

        if self.use_depth:
            if s.depth_path is None:
                raise RuntimeError(f"use_depth=True but sample has no depth: {s}")
            if s.depth_path.lower().endswith(".png"):
                depth = load_png_depth(s.depth_path)
            elif s.depth_path.lower().endswith(".npy"):
                depth = load_npy_depth(s.depth_path)
            else:
                raise RuntimeError(f"Unknown depth format: {s.depth_path}")
            depth = normalize_depth(depth, max_depth_clip=self.depth_clip)  # (H,W) float [0,1]
        else:
            depth = None

        rgb_r = rgb
        mask_r = mask01

        if depth is not None:
            depth_r = normalize_depth(depth, max_depth_clip=1.0)
            img = np.concatenate([rgb_r, depth_r[..., None]], axis=2)
        else:
            img = rgb_r

        img_t = torch.from_numpy(img.transpose(2, 0, 1)).float()           # [C,H,W]
        mask_t = torch.from_numpy(mask_r[None, ...].astype(np.float32))    # [1,H,W]
        bbox_t = torch.from_numpy(bbox).float()                            # [4]
        label_t = torch.tensor(s.label, dtype=torch.long)

        meta = {
            "rgb_path": s.rgb_path,
            "mask_path": s.mask_path,
            "depth_path": (s.depth_path if s.depth_path is not None else ""),
            "clip_id": s.clip_id,
            "frame_id": s.frame_id,
            "source": s.source,
        }

        return img_t, mask_t, bbox_t, label_t, meta


def make_train_val_loaders(
    final_data_root: str,
    batch_size: int = 8,
    num_workers: int = 4,
    out_hw: Tuple[int, int] = (256, 256),
    seed: int = 42,
    use_depth: bool = False,
    include_rgb_only: bool = True,
    include_rgbd: bool = True,
    bbox_margin: int = 2,
    depth_clip: Optional[float] = None,
    n_val_subjects: int = 6,
    split_json_path: Optional[str] = None,
    save_split_json_path: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader]:

    samples_all = build_samples_trainval(
        final_data_root=final_data_root,
        include_rgb_only=include_rgb_only,
        include_rgbd=include_rgbd,
        use_depth=use_depth,
    )

    clip_ids = sorted({s.clip_id for s in samples_all})

    if split_json_path and os.path.isfile(split_json_path):
        train_clip_ids, val_clip_ids, _meta = load_split_json(split_json_path)
        train_subjects = _meta.get("train_subjects", [])
        val_subjects = _meta.get("val_subjects", [])
    else:
        train_clip_ids, val_clip_ids, train_subjects, val_subjects = make_subject_level_split(
            clip_ids=clip_ids, n_val_subjects=n_val_subjects, seed=seed
        )

        if save_split_json_path:
            meta = {
                "seed": seed,
                "split_mode": "subject",
                "n_val_subjects": n_val_subjects,
                "use_depth": use_depth,
                "include_rgb_only": include_rgb_only,
                "include_rgbd": include_rgbd,
                "num_total_clips": len(clip_ids),
                "num_train_clips": len(train_clip_ids),
                "num_val_clips": len(val_clip_ids),
                "train_subjects": train_subjects,
                "val_subjects": val_subjects,
            }
            save_split_json(save_split_json_path, train_clip_ids, val_clip_ids, meta=meta)

    train_samples, val_samples = split_samples_by_clip_id(
        samples_all, train_clip_ids, val_clip_ids, clip_id_attr="clip_id"
    )

    train_ds = GestureMultiTaskDataset(
        train_samples,
        use_depth=use_depth,
        out_hw=out_hw,
        bbox_margin=bbox_margin,
        depth_clip=depth_clip,
    )
    val_ds = GestureMultiTaskDataset(
        val_samples,
        use_depth=use_depth,
        out_hw=out_hw,
        bbox_margin=bbox_margin,
        depth_clip=depth_clip,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return train_loader, val_loader


def make_test_loader(
    final_data_root: str,
    batch_size: int = 8,
    num_workers: int = 4,
    out_hw: Tuple[int, int] = None,
    use_depth: bool = True,
    bbox_margin: int = 2,
    depth_clip: Optional[float] = None,
) -> DataLoader:
    test_samples = build_samples_test(final_data_root, use_depth=use_depth)
    test_ds = GestureMultiTaskDataset(
        test_samples, use_depth=use_depth, out_hw=out_hw,
        bbox_margin=bbox_margin, depth_clip=depth_clip
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False
    )
    return test_loader

def _overlay_and_save(rgb01: np.ndarray, mask01: np.ndarray, bbox_xyxy: Tuple[int,int,int,int], save_path: str) -> None:
    img = (rgb01 * 255).clip(0,255).astype(np.uint8).copy()
    H,W,_ = img.shape

    # overlay mask in green
    m = mask01.astype(bool)
    img[m, 1] = np.maximum(img[m, 1], 180)

    # draw bbox (red)
    x1,y1,x2,y2 = bbox_xyxy
    x1 = int(np.clip(x1,0,W-1)); x2 = int(np.clip(x2,0,W))
    y1 = int(np.clip(y1,0,H-1)); y2 = int(np.clip(y2,0,H))
    t = 2
    img[y1:y1+t, x1:x2, 0] = 255
    img[y2-t:y2, x1:x2, 0] = 255
    img[y1:y2, x1:x1+t, 0] = 255
    img[y1:y2, x2-t:x2, 0] = 255

    Image.fromarray(img).save(save_path)


if __name__ == "__main__":

    FINAL_DATA_ROOT = r"D:\UCL\COMP0248 Object Detection and Classification\cwk1\final_data"

    train_loader, val_loader = make_train_val_loaders(
        final_data_root=FINAL_DATA_ROOT,
        batch_size=8,
        num_workers=2,
        out_hw=(256,256),
        val_ratio=0.2,
        seed=42,
        use_depth=False,
        include_rgb_only=True,
        include_rgbd=True,
    )
    print("RGB baseline:", len(train_loader.dataset), len(val_loader.dataset))

    train_loader_d, val_loader_d = make_train_val_loaders(
        final_data_root=FINAL_DATA_ROOT,
        batch_size=8,
        num_workers=2,
        out_hw=(256,256),
        val_ratio=0.2,
        seed=42,
        use_depth=True,
        include_rgb_only=False,
        include_rgbd=True,
    )
    print("RGB-D:", len(train_loader_d.dataset), len(val_loader_d.dataset))

    out_dir = os.path.join(os.getcwd(), "sanity_overlays")
    safe_makedirs(out_dir)

    ds = val_loader.dataset
    for i in range(min(10, len(ds))):
        img_t, mask_t, bbox_t, label_t, meta = ds[i]

        C,H,W = img_t.shape
        rgb = img_t[:3].permute(1,2,0).numpy()  # (H,W,3) [0,1]
        mask = mask_t[0].numpy().astype(np.uint8)

        x1 = int(bbox_t[0].item() * W); y1 = int(bbox_t[1].item() * H)
        x2 = int(bbox_t[2].item() * W); y2 = int(bbox_t[3].item() * H)
        save_path = os.path.join(out_dir, f"{i:03d}_y{label_t.item()}_{meta['source']}.png")
        _overlay_and_save(rgb, mask, (x1,y1,x2,y2), save_path)

    print("Saved sanity overlays to:", out_dir)