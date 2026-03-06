from __future__ import annotations

import json
import os
import random
from typing import Iterable, List, Optional, Tuple


def _extract_subject_from_clip_id(clip_id: str) -> str:

    parts = clip_id.split("/")
    if len(parts) < 2:
        raise ValueError(f"Bad clip_id format (cannot extract subject): {clip_id}")
    return parts[1]


def make_subject_level_split(
    clip_ids: List[str],
    n_val_subjects: int = 6,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str], List[str]]:

    clip_ids = list(sorted(set(clip_ids)))

    # collect unique subjects
    subjects = sorted({_extract_subject_from_clip_id(cid) for cid in clip_ids})

    if n_val_subjects <= 0 or n_val_subjects >= len(subjects):
        raise ValueError(
            f"n_val_subjects must be in [1, {len(subjects) - 1}], got {n_val_subjects}"
        )

    rng = random.Random(seed)
    rng.shuffle(subjects)

    val_subjects = subjects[:n_val_subjects]
    train_subjects = subjects[n_val_subjects:]
    val_set = set(val_subjects)

    train_clip_ids: List[str] = []
    val_clip_ids: List[str] = []

    for cid in clip_ids:
        subj = _extract_subject_from_clip_id(cid)
        if subj in val_set:
            val_clip_ids.append(cid)
        else:
            train_clip_ids.append(cid)

    return train_clip_ids, val_clip_ids, train_subjects, val_subjects


def split_samples_by_clip_id(
    samples: List[object],
    train_clip_ids: Iterable[str],
    val_clip_ids: Iterable[str],
    clip_id_attr: str = "clip_id",
) -> Tuple[List[object], List[object]]:

    train_set = set(train_clip_ids)
    val_set = set(val_clip_ids)

    train_samples: List[object] = []
    val_samples: List[object] = []

    for s in samples:
        cid = getattr(s, clip_id_attr)
        if cid in val_set:
            val_samples.append(s)
        elif cid in train_set:
            train_samples.append(s)
        else:
            train_samples.append(s)

    return train_samples, val_samples


def save_split_json(
    path: str,
    train_clip_ids: List[str],
    val_clip_ids: List[str],
    meta: Optional[dict] = None,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "train_clip_ids": list(train_clip_ids),
        "val_clip_ids": list(val_clip_ids),
        "meta": meta or {},
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_split_json(path: str) -> Tuple[List[str], List[str], dict]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    train_ids = payload["train_clip_ids"]
    val_ids = payload["val_clip_ids"]
    meta = payload.get("meta", {})
    return train_ids, val_ids, meta