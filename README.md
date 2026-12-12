# JMBL: Joint MAE + Symmetric BYOL Pretraining

Self-supervised pretraining script combining **Masked Autoencoders (MAE)** reconstruction and **Symmetric BYOL** representation learning on a Vision Transformer backbone (`vit_tiny_patch16_224` via `timm`), aligned with the **JMBL Single Mini-Batch Pretraining Iteration** algorithm.

---

## Overview

For each mini-batch of images, the script generates two augmented views (`view1`, `view2`) and computes up to two loss terms gated by `MAE_LOSS_WEIGHT` ($\alpha$) and `BYOL_LOSS_WEIGHT` ($\beta$):

* **MAE Branch ($\alpha > 0$):** Patches `view1`, masks `MASK_RATIO` ($\rho = 0.75$) of tokens at random, encodes visible tokens with the online ViT encoder, reconstructs normalized patch targets through the ViT decoder, and computes MSE reconstruction loss on masked patches.
* **Symmetric BYOL Branch ($\beta > 0$):** Extracts representations from both `view1` and `view2` using the online encoder + projector + predictor, compares them against stop-gradient target encoder + target projector representations across both view pairs, and updates target parameters via cosine-scheduled Exponential Moving Average (EMA).
* **Optimization & Checkpointing:** Performs a single backward pass over active parameters (`total_loss.backward()`), clips gradients (`max_norm=1.0`), steps `AdamW` with a cosine learning rate schedule, saves the latest training state every epoch (`mae_byol_state.pth`), writes periodic snapshots every `SAVE_EVERY` epochs, and exports reconstruction grids every 10 epochs when $\alpha > 0$.

---

## Requirements

* Python 3.9+
* `torch` and `torchvision` (supports CUDA, Apple Silicon `mps`, or CPU fallback)
* `timm`
* `numpy`
* `Pillow` (`PIL`)
* `tqdm`

Install dependencies with:

```bash
pip install torch torchvision timm numpy pillow tqdm
```

---

## Configuration

Edit the constants at the top of the script before running:

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `PRETRAIN_DIR` | `"/Users/mac/Desktop/ASTU/Datasets/Pretraining/pretraining_set"` | Root directory scanned recursively for unlabeled images (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`). |
| `OUTPUT_DIR` | `"mae_byol_more_mae"` | Base directory for `checkpoints/` and `reconstructions/`. |
| `RESUME_CHECKPOINT` | `TRAINING_STATE_PATH` | Path to a saved `.pth` state file to resume from; set to `None` or a non-existent path to start fresh. |
| `IMAGE_SIZE` / `PATCH_SIZE` | `224` / `16` | Input spatial resolution and patch size (`196` patches per image). |
| `MASK_RATIO` | `0.75` | Fraction of patches masked out in the MAE encoder pass. |
| `BATCH_SIZE` | `64` | Mini-batch size (`drop_last=True`). |
| `ENCODER_MODEL_NAME` | `"vit_tiny_patch16_224"` | Backbone passed to `timm.create_model(..., pretrained=False, num_classes=0)`. |
| `DECODER_EMBED_DIM` / `DECODER_DEPTH` / `DECODER_NUM_HEADS` | `192` / `4` / `3` | MAE decoder dimensions. |
| `PROJECTION_DIM` | `256` | Output dimension of the BYOL projector and predictor MLPs. |
| `MAE_LOSS_WEIGHT` ($\alpha$) | `1.0` | Weight for MAE loss (`> 0` enables the MAE branch). |
| `BYOL_LOSS_WEIGHT` ($\beta$) | `0.5` | Weight for symmetric BYOL loss (`> 0` enables the BYOL branch and EMA target updates). |
| `MOMENTUM_BASE` | `0.996` | Base EMA momentum annealed via a cosine schedule across `END_EPOCH`. |
| `END_EPOCH` | `300` | Total number of training epochs. |
| `LEARNING_RATE` / `MIN_LR` / `WEIGHT_DECAY` | `1.5e-4` / `1e-6` / `0.05` | `AdamW` (`betas=(0.9, 0.95)`) and `CosineAnnealingLR` settings. |
| `SAVE_EVERY` | `50` | Epoch interval for saving numbered checkpoint snapshots (`mae_byol_epoch_XXX.pth`). |

---

## Usage

1. Set `PRETRAIN_DIR` to your dataset folder.
2. Run the training script:

```bash
python train_jmbl.py
```

### Outputs

* `mae_byol_more_mae/checkpoints/mae_byol_state.pth`: Latest state dictionary (`epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `momentum`), overwritten after every epoch.
* `mae_byol_more_mae/checkpoints/mae_byol_epoch_XXX.pth`: Snapshot saved every `SAVE_EVERY` epochs and at `END_EPOCH`.
* `mae_byol_more_mae/reconstructions/recon_epoch_XXX.png`: Side-by-side grid (top row: original views; bottom row: MAE reconstructions) saved every 10 epochs and at `END_EPOCH` when `MAE_LOSS_WEIGHT > 0`.

---

## Resuming Training

By default, `RESUME_CHECKPOINT` points to `mae_byol_state.pth`. If that file exists when the script starts, it restores `model`, `optimizer`, and `scheduler` states (`weights_only=False`) and continues from `checkpoint["epoch"] + 1`. To start a clean run in the same directory without loading an existing state file, remove or rename `mae_byol_state.pth` or point `RESUME_CHECKPOINT` to a different path.
