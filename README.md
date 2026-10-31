# Endoscopy Image Analysis (HyperKvasir)

This repo contains three pieces of work on [HyperKvasir](https://datasets.simula.no/hyper-kvasir/) endoscopy data:

1. **Cecum classification**: ResNet-50 fine-tuning ([training.py](training.py)), with Grad-CAM inspection ([image_exploration.ipynb](image_exploration.ipynb)).
2. **Polyp detection**: YOLO bounding-box detector ([image_detection.ipynb](image_detection.ipynb), [yolo.py](yolo.py), [polyp.yaml](polyp.yaml)).
3. **Polyp segmentation**: YOLO instance-segmentation model ([image_segmentation.ipynb](image_segmentation.ipynb), [polyp_segmentation.yaml](polyp_segmentation.yaml)).

Dataset paths in the scripts, notebooks and YAML files point to a local `D:/` drive; edit them for your machine.

## 1. ResNet-50 cecum classification

Fine-tunes an ImageNet-pretrained ResNet-50 to perform **binary classification** on lower-GI-tract endoscopy images: *cecum* vs. *not cecum*. Training is done in [training.py](training.py).

### Data

- Dataset: the lower-GI-tract labeled images from [HyperKvasir](https://datasets.simula.no/hyper-kvasir/), loaded with `torchvision.datasets.ImageFolder` (one sub-folder per class).
- The path is hard-coded in `training.py` (`root=...`); edit it to point to your local copy.
- Multi-class folder labels are collapsed into a binary target (`1` = cecum, `0` = everything else).

#### Split

- 80% train / 20% validation, using scikit-learn's `train_test_split` **stratified on the binary cecum label** with `random_state=42`. Both sets therefore contain cecum images in the same proportion, and the split is reproducible between runs.
- Two `ImageFolder` instances (one per transform) are wrapped in `Subset`s using the same indices, so training and validation get different transforms without overlapping.

#### Transforms

| | Training | Validation |
| --- | --- | --- |
| Resize | 224×224 | 224×224 |
| Scope-guide mask | bottom-left 70×70 px blacked out | same |
| Augmentation | random horizontal flip, random vertical flip, random rotation (±20°) | none |
| Normalization | ImageNet mean/std | ImageNet mean/std |

### Handling class imbalance

Cecum images are a minority. The training loader uses a `WeightedRandomSampler` (with replacement, one epoch = number of training samples) with inverse-class-frequency weights, so each batch is drawn roughly evenly from both classes. The loss itself is unweighted (`pos_weight` is computed in the script but not currently passed to the loss).

### Model

- `torchvision` ResNet-50 with `IMAGENET1K_V2` weights.
- All parameters are frozen, then **`layer4`** (the last residual block) is unfrozen for fine-tuning.
- The original 1000-class `fc` layer is replaced with: `Linear(2048→256) → ReLU → Dropout(0.5) → Linear(256→1)`. The head outputs a raw logit; the sigmoid is applied inside the loss (training) and explicitly at evaluation time.

### Training setup

| Setting | Value |
| --- | --- |
| Epochs | 20 |
| Batch size | 32 (train and validation) |
| Optimizer | Adam, lr = 1e-5 (trainable params only) |
| Loss | `BCEWithLogitsLoss` (no `pos_weight`) |
| Label smoothing | Manual, α = 0.1: training targets become `y·0.9 + 0.05` (1 → 0.95, 0 → 0.05). Validation uses hard labels |
| Scheduler | `ReduceLROnPlateau` on validation loss (factor 0.5, patience 3) |
| Precision | Mixed precision (`autocast` + `GradScaler`) |
| Device | CUDA if available, otherwise CPU |
| DataLoader workers | 4, `pin_memory=True` |

### Per-epoch output

Each epoch runs a training pass, then a validation pass (no gradients), and prints:

- training loss and validation loss (averaged over batches; note the training loss uses smoothed labels, so the two are not directly comparable)
- validation **accuracy** (threshold: sigmoid output > 0.5)
- validation **sensitivity** (recall for cecum: TP / (TP + FN))
- current learning rate

Example line:

```
Epoch 1/20 | Train loss: ... | Val loss: ... | Accuracy: ... | Sensitivity: ... | LR: 1.00e-05
```

At startup nothing is printed beyond this; each time the validation loss improves, `Best model saved at epoch N` is printed and the weights are written to `best_model.pth`.

### Running

```
python training.py
```

Requires `torch`, `torchvision` and `scikit-learn`. The training loop is wrapped in `training_loop()` and runs under `if __name__ == "__main__":`, which is needed for the multi-worker DataLoaders on Windows.

### Scope-guide shortcut (Grad-CAM)

Grad-CAM on an earlier model (`image_exploration.ipynb`, targeting `layer4[-1]`) showed it was keying on the scope-position guide graphic in the bottom-left corner of each frame rather than on anatomical landmarks. `mask_scope_guide` in `training.py` now zeroes that corner (`img[-70:, :70]`) for both training and validation.

## 2. Polyp detection (YOLO)

[image_detection.ipynb](image_detection.ipynb) walks through the pipeline:

1. Convert HyperKvasir `bounding-boxes.json` into YOLO label files (normalized center x/y, width, height; one class, `polyp`).
2. Random 80/20 train/val split into `polyp_detection/images|labels/{train,val}`.
3. Train with Ultralytics (`yolo11s.pt`, 50 epochs, `imgsz=640`, batch 32). [yolo.py](yolo.py) is a standalone version using `yolov8n.pt`.
4. Run inference on a single image or on a video with ByteTrack tracking.

Dataset config: [polyp.yaml](polyp.yaml).

## 3. Polyp segmentation (YOLO)

[image_segmentation.ipynb](image_segmentation.ipynb):

1. Convert the HyperKvasir binary masks to YOLO segmentation polygons (contours smaller than `MIN_AREA = 100` px are dropped).
2. Seeded (42) 80/20 train/val split, then sanity checks: polygon overlays, mask/image dimension agreement, image/label pairing.
3. Train `yolo11s-seg.pt` (100 epochs, `imgsz=640`, batch 16) using [polyp_segmentation.yaml](polyp_segmentation.yaml).
4. **Negatives**: since every training image contained a polyp, 40 polyp-free images each from the `cecum` and `bbps-2-3` classes were added (empty label files) and the model retrained as `seg_with_negatives`.
5. Compare the two models on video: per-frame mask area, and false detections on a polyp-free recording. For the negatives model, the notebook records 13 false detections (about 39 per minute) and the polyp detected in 77% of the frames where it is visible.

## Setup

```
pip install -r requirements.txt
pip install ultralytics   # needed for sections 2 and 3
```

Large artifacts (`*.pth`, `*.pt`, `runs/`, `weights/`, `labels/`, `data/`) are git-ignored.
