# run_vis.py
import os
import argparse
import torch

from src.dataloader import make_train_val_loaders, make_test_loader
from src.visualise import load_model_from_ckpt, export_overlays


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint .pt (e.g., outputs/models/baseline_rgb_best.pt)")
    p.add_argument("--out_dir", type=str, required=True, help="Output dir (same as training out_dir)")
    p.add_argument("--split_json", type=str, default="", help="Split json used in training (recommended)")
    p.add_argument("--use_depth", action="store_true", help="Must match the checkpoint input type")
    p.add_argument("--rgbd_only", action="store_true", help="If the training was rgbd_only, set this so val loader matches")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--max_images", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()

def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_hw = (args.img_size, args.img_size)

    # match training data regime
    include_rgb_only = not args.rgbd_only
    include_rgbd = True

    # loaders (val uses same split)
    train_loader, val_loader = make_train_val_loaders(
        final_data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        out_hw=out_hw,
        seed=42,        # ignored if split_json exists; kept for signature
        use_depth=args.use_depth,
        include_rgb_only=include_rgb_only,
        include_rgbd=include_rgbd,
        split_json_path=(args.split_json if args.split_json else None),
        save_split_json_path=None,
    )

    test_loader = make_test_loader(
        final_data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        out_hw=out_hw,
        use_depth=args.use_depth,
    )

    model = load_model_from_ckpt(args.ckpt, use_depth=args.use_depth, device=device)

    # output folders
    vis_root = os.path.join(args.out_dir, "vis")
    val_out = os.path.join(vis_root, "val")
    test_out = os.path.join(vis_root, "test")
    os.makedirs(val_out, exist_ok=True)
    os.makedirs(test_out, exist_ok=True)

    export_overlays(
        model=model,
        loader=val_loader,
        device=device,
        out_dir=val_out,
        split_name="val",
        max_images=args.max_images,
        seed=args.seed,
    )
    export_overlays(
        model=model,
        loader=test_loader,
        device=device,
        out_dir=test_out,
        split_name="test",
        max_images=args.max_images,
        seed=args.seed,
    )

    print("Saved overlays to:")
    print(" ", val_out)
    print(" ", test_out)


if __name__ == "__main__":
    main()