# Multi-Task Gesture Understanding Project

A coursework submission for multi-task hand gesture understanding, including:

- gesture classification
- hand bounding box detection
- hand segmentation

This repository is mainly provided so the marker can:

1. run the training scripts;
2. locate saved checkpoints;
3. optionally run visualization on saved checkpoints.

---

## Important notes

### 1) The full dataset is **not included**

This submitted repository does **not** contain the complete dataset used for the main experiments.

Following the coursework requirement, only a **small personally collected subset** is included in the final code package. Therefore:

- the codebase is runnable;
- the saved checkpoints can be inspected and reused;
- full reproduction of all reported results from scratch is **not expected** using only the submitted files.

So this repository should be treated mainly as:

- a runnable code submission;
- a checkpoint-based demonstration;
- a reference implementation of the training / visualization pipeline.

### 2) The main goal of this README

The main purpose of this README is to help the marker:

- run `run_train.py` or `run_train_baseline.py` successfully;
- find the saved checkpoints quickly;
- run `run_vis.py` if needed.

### 3) `run_plot.py` is **not recommended** for direct reproduction

`run_plot.py` is included for completeness, but it is **not recommended** as the main entry point in the submitted package.

When organizing the final repository, some baseline / improved outputs were renamed with extra suffixes for clarity. Because of this, the internal hard-coded paths in `run_plot.py` may no longer exactly match the saved file names.

So, if someone wants to use `run_plot.py`, they will usually need to:

- open the script manually;
- replace the relevant paths inside the file.

For marking purposes, the recommended scripts are:

- `run_train.py`
- `run_train_baseline.py`
- `run_vis.py`

---

## Repository structure

A simplified structure is:

```text
PROJECT_ROOT/
├── run_train.py
├── run_train_baseline.py
├── run_vis.py
├── run_plot.py
├── requirements.txt
├── src/
│   ├── dataloader.py
│   ├── dataset_split.py
│   ├── evaluate.py
│   ├── losses.py
│   ├── model_baseline.py
│   ├── model_improving.py
│   ├── train.py
│   ├── utils.py
│   └── visualise.py
├── outputs/
│   ├── models/
│   ├── logs/
│   ├── splits/
│   ├── figures/
│   └── vis/
└── final_data/
```

### About `/src`

The files inside `/src` are **not intended to be run directly**. They are called by the root-level entry scripts.

Most file names are self-explanatory:

- `dataloader.py`: dataset loading
- `dataset_split.py`: data split logic
- `evaluate.py`: evaluation functions
- `losses.py`: loss definitions
- `train.py`: training loop
- `utils.py`: utility functions
- `model_baseline.py`: baseline model definition
- `model_improving.py`: improved model definition
- `visualise.py`: overlay export utilities

**Note:** `visualise.py` is mainly used for exporting qualitative overlay results. It is **not** the script for plotting training curves or report figures.

---

## Model file naming

This is the most important thing to check before running model-related scripts.

Some scripts import the model as:

```python
from src.model import GestureNet
```

However, in this repository, the two model definitions are saved separately for clarity:

- `src/model_baseline.py`
- `src/model_improving.py`

So, before running scripts that expect `src/model.py`, please make sure that `src/model.py` corresponds to the model you want to use.

### Recommended solution

If you want to use the baseline model:

```bash
cp src/model_baseline.py src/model.py
```

If you want to use the improved model:

```bash
cp src/model_improving.py src/model.py
```

If `cp` is unavailable, simply duplicate the desired file manually and rename it as `model.py`.

### Exception

`run_train_baseline.py` directly imports `src.model_baseline`, so it can be used without creating `src/model.py`.

---

## Setup

Install dependencies first:

```bash
pip install -r requirements.txt
```

The dependency list is provided separately in `requirements.txt`.

---

## Quick start

### Option A: fastest way to inspect the submission

1. Install dependencies.
2. Go to the saved checkpoint folder.
3. Pick a checkpoint.
4. Run `run_vis.py` on that checkpoint.

### Option B: run baseline training

1. Install dependencies.
2. Make sure the included small dataset subset is available.
3. Run `run_train_baseline.py`.
4. Check the saved checkpoint under `outputs/models/`.
5. Optionally run `run_vis.py`.

### Option C: run the generic training script

1. Copy the desired model file to `src/model.py`.
2. Run `run_train.py`.
3. Check the saved checkpoint under `outputs/models/`.
4. Optionally run `run_vis.py`.

---

## Main entry scripts

## 1. `run_train.py`

This is the main configurable training script.

### Common arguments

- `--data_root`: dataset root
- `--out_dir`: output directory
- `--epochs`: number of epochs
- `--batch_size`: batch size
- `--num_workers`: dataloader workers
- `--img_size`: resized image size
- `--val_ratio`: validation ratio
- `--seed`: random seed
- `--use_depth`: use RGB-D input
- `--rgbd_only`: use RGB-D-only subset
- `--rgb_only`: use RGB-only subset
- `--amp`: mixed precision on CUDA
- `--split_json`: reuse a saved split
- `--save_split`: save generated split

### Recommended Linux command

```bash
python run_train.py \
  --data_root CHANGE_DATA_ROOT \
  --out_dir CHANGE_OUTPUT_DIR \
  --epochs 120 \
  --batch_size 16 \
  --num_workers 0 \
  --save_split \
  --amp \
  --rgb_only
```

### Example with RGB-D input (DO NOT USE THIS)

```bash
python run_train.py \
  --data_root CHANGE_DATA_ROOT \
  --out_dir CHANGE_OUTPUT_DIR \
  --epochs 120 \
  --batch_size 16 \
  --num_workers 0 \
  --seed 42 \
  --save_split \
  --use_depth \
  --amp
```

### Example with an existing split file

```bash
python run_train.py \
  --data_root CHANGE_DATA_ROOT \
  --out_dir CHANGE_OUTPUT_DIR \
  --epochs 120 \
  --batch_size 16 \
  --num_workers 0 \
  --split_json CHANGE_SPLIT_JSON_PATH \
  --amp
```

### Output folders

The script will typically create these folders under `OUTPUT_DIR`:

- `models/`
- `logs/`
- `figures/`
- `splits/`
- `vis/`

---

## 2. `run_train_baseline.py`

This is the simplest way to train the baseline model, because it imports `src.model_baseline` directly.

### Recommended Linux command

```bash
python run_train_baseline.py \
  --data_root CHANGE_DATA_ROOT \
  --out_dir CHANGE_OUTPUT_DIR \
  --epochs 120 \
  --batch_size 16 \
  --num_workers 0 \
  --save_split \
  --amp \
  --rgb_only
```

### RGB-D example (DO NOT USE THIS)

```bash
python run_train_baseline.py \
  --data_root FINAL_DATA_ROOT \
  --out_dir OUTPUT_DIR \
  --epochs 30 \
  --batch_size 16 \
  --num_workers 0 \
  --seed 42 \
  --save_split \
  --use_depth \
  --amp
```

---

## 3. `run_vis.py`

This script exports qualitative overlay visualizations using a saved checkpoint.

### Common arguments

- `--data_root`: dataset root
- `--ckpt`: checkpoint path
- `--out_dir`: output directory
- `--split_json`: split file used during training
- `--use_depth`: must match the checkpoint input type
- `--rgbd_only`: use this if the checkpoint was trained with the RGB-D-only regime
- `--batch_size`
- `--num_workers`
- `--img_size`
- `--max_images`
- `--seed`

### Recommended Linux command

```bash
python run_vis.py \
  --data_root CHANGE_DATA_ROOT \
  --ckpt CHANGE_CHECKPOINT_PATH \
  --out_dir CHANGE_OUTPUT_DIR \
  --split_json CHANGE_SPLIT_JSON_PATH \
  --batch_size 8 \
  --num_workers 0 \
  --max_images 60
```

### Output location

The generated visualization overlay results are typically saved under:

```text
OUTPUT_DIR/vis/val/
OUTPUT_DIR/vis/test/
```

---

## 4. `run_plot.py`

This file is included for completeness, but it is **not the recommended entry point** in the submitted package.

Because the saved outputs were renamed during final cleanup, anyone who wants to run this script should expect to:

- open `run_plot.py` manually;
- replace the relevant internal paths;
- check all checkpoint / log / split / output file names one by one.

So for marking purposes, this script can be safely ignored unless manual path editing is intended.

---

## Where to find saved checkpoints

Saved checkpoints are located under:

```text
outputs/models/
```

This is the main folder the marker should check first.

If saved outputs are already included in the submitted package, the easiest workflow is:

1. open `outputs/models/`;
2. choose a checkpoint;
3. run `run_vis.py` using that checkpoint.

---

## Recommended marking workflow

### Fastest inspection workflow

1. Install dependencies from `requirements.txt`.
2. Check `outputs/models/`.
3. Choose an existing checkpoint.
4. Run `run_vis.py` on that checkpoint.

### If training needs to be tested

Use either:

```bash
python run_train_baseline.py ...
```

or

```bash
python run_train.py ...
```

depending on whether the baseline-specific or generic model entry is preferred.

---

## Notes for Linux / shared compute servers

These commands are written in Linux-compatible style because the code may be run on university shared compute servers.

Recommendations:

- use forward slashes in paths, for example `/home/USER/project/final_data`
- keep placeholder paths such as `DATA_ROOT` and `OUTPUT_DIR` replaced with real absolute paths
- use `--num_workers` according to the server environment
- use `--amp` when CUDA is available
- if using an RGB-D checkpoint, add `--use_depth`(in my project there is **NOTHING** about RGB-D)
- make sure the checkpoint architecture matches the imported model definition

---

## Common issues

### `data_root is empty`

Please pass:

```bash
--data_root DATA_ROOT
```

or set the environment variable accordingly.

### Checkpoint cannot be loaded

Usually this means the active model definition does not match the checkpoint.

Please check whether:

- `src/model.py` matches the intended architecture, or
- `run_train_baseline.py` should be used instead.

### Input channel mismatch

If the checkpoint was trained with RGB-D input, then compatible scripts must also include:

```bash
--use_depth
```

### Validation split inconsistency

If you want validation visualization to match the original training split, pass:

```bash
--split_json SPLIT_JSON_PATH
```

### `run_plot.py` path errors

This is expected unless the internal paths are manually updated.

---

## Final note

This repository is submitted mainly as a **runnable codebase with saved checkpoints**, not as a full-dataset reproduction package.

For the submitted version, the most reliable workflow is:

1. run `run_train.py` or `run_train_baseline.py` if needed;
2. locate checkpoints in `outputs/models/`;
3. run `run_vis.py` to generate overlay examples.

If full reproduction of all original experiments is required, the complete training dataset would also be needed, and that dataset is not included in this submission.
