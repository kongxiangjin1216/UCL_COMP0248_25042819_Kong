import os
import argparse
import random
from typing import Optional

import numpy as np
import torch

from src.dataloader import make_train_val_loaders, make_test_loader
from src.model_baseline import GestureNet
from src.losses import MultiTaskLoss
from src.train import train_baseline
from src.evaluate import evaluate_epoch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # reproducibility flags (a bit slower but stable)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # may help determinism for matmul on some setups
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default=os.environ.get("FINAL_DATA_ROOT", ""),
                   help="Path to final_data (can also set env FINAL_DATA_ROOT)")
    p.add_argument("--out_dir", type=str, default=os.environ.get("OUT_DIR", "outputs"),
                   help="Output directory (models/logs/figures/splits/vis). Can also set env OUT_DIR.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)

    # baseline / depth
    p.add_argument("--use_depth", action="store_true", help="Use RGB-D input (4 channels).")
    p.add_argument("--rgbd_only", action="store_true",
                   help="If set: train only on rgb_depth_annotations (fair for comparing RGB vs RGB-D).")
    p.add_argument("--rgb_only", action="store_true",
                   help="Use only RGB_annotations_only/rgb_only dataset.")

    # perf
    p.add_argument("--amp", action="store_true", help="Use mixed precision AMP on CUDA.")

    # NEW: split reuse/save
    p.add_argument("--split_json", type=str, default="",
                   help="Path to a saved split json. If provided and exists, reuse it.")
    p.add_argument("--save_split", action="store_true",
                   help="If set and split_json is not provided, save generated split into out_dir/splits/")

    return p.parse_args()


def ensure_out_dirs(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "splits"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "vis"), exist_ok=True)


def build_split_paths(args) -> tuple[Optional[str], Optional[str]]:

    split_json_path = args.split_json.strip() if args.split_json else ""
    split_json_path_to_load = split_json_path if (split_json_path and os.path.isfile(split_json_path)) else None

    split_json_path_to_save = None
    if args.save_split and split_json_path_to_load is None:
        # auto name encodes seed/val_ratio/data regime
        tag = "rgbdonly" if args.rgbd_only else "all"
        split_name = f"split_seed{args.seed}_val{args.val_ratio:.2f}_{tag}.json"
        split_json_path_to_save = os.path.join(args.out_dir, "splits", split_name)

    return split_json_path_to_load, split_json_path_to_save


def main():
    args = parse_args()
    if not args.data_root:
        raise ValueError("data_root is empty. Provide --data_root or set env FINAL_DATA_ROOT.")

    ensure_out_dirs(args.out_dir)
    seed_everything(args.seed)

    # GPU setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    if device.type == "cuda":
        print("CUDA:", torch.version.cuda)
        print("GPU:", torch.cuda.get_device_name(0))

    out_hw = (args.img_size, args.img_size)

    # # Decide which subsets to include
    if args.rgb_only:
        include_rgb_only = True
        include_rgbd = False
    elif args.rgbd_only:
        include_rgb_only = False
        include_rgbd = True
    else:
        include_rgb_only = True
        include_rgbd = True

    split_json_path_to_load, split_json_path_to_save = build_split_paths(args)
    if split_json_path_to_load:
        print("Using split json:", split_json_path_to_load)
    elif split_json_path_to_save:
        print("Will save split json to:", split_json_path_to_save)
    else:
        print("Using on-the-fly split (not saved).")

    # Loaders
    train_loader, val_loader = make_train_val_loaders(
        final_data_root=args.data_root,
        n_val_subjects=6,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        out_hw=out_hw,
        seed=args.seed,
        use_depth=args.use_depth,
        include_rgb_only=include_rgb_only,
        include_rgbd=include_rgbd,
        bbox_margin=2,
        split_json_path=split_json_path_to_load,
        save_split_json_path=split_json_path_to_save,
    )

    sample = next(iter(train_loader))

    imgs = sample["image"] if isinstance(sample, dict) else sample[0]

    print("\n========== INPUT SHAPE DEBUG ==========")
    print("Train batch image shape:", imgs.shape)
    print("Batch size:", imgs.shape[0])
    print("Channels:", imgs.shape[1])
    print("Height:", imgs.shape[2])
    print("Width:", imgs.shape[3])
    print("=======================================\n")

    print("Train samples:", len(train_loader.dataset))
    print("Val samples:", len(val_loader.dataset))

    in_channels = 4 if args.use_depth else 3
    model = GestureNet(in_channels=in_channels, num_classes=10)

    criterion = MultiTaskLoss(w_cls=1.0, w_box=1.0, w_seg=1.0, w_dice=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)

    run_name = "baseline_rgbd" if args.use_depth else "baseline_rgb"
    if args.rgbd_only and not args.use_depth:
        run_name = "baseline_rgb_on_rgbd_only"  # for fair comparison

    best_ckpt = train_baseline(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        criterion=criterion,
        optimizer=optimizer,
        epochs=args.epochs,
        out_dir=args.out_dir,
        run_name=run_name,
        num_classes=10,
        print_every=50,
        save_best_on="seg_mean_iou",
        use_amp=args.amp,
    )

    # Optional test eval (keep consistent input channels)
    test_loader = make_test_loader(
        final_data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        out_hw=out_hw,
        use_depth=args.use_depth,
    )

    # --- debug info ---
    print("\n========== TEST DATASET INFO ==========")
    print("Test samples:", len(test_loader.dataset))
    print("Test batches:", len(test_loader))
    print("======================================\n")

    ckpt = torch.load(best_ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.to(device)

    test_metrics, test_cm = evaluate_epoch(model, test_loader, device=device, num_classes=10)
    print("TEST metrics:", test_metrics)


if __name__ == "__main__":
    main()