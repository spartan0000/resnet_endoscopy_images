"""ResNet-50 vs ViT on HyperKvasir cecum classification (same data, split, loop).

Examples:
    python train_vit.py --arch vit_b_16
    python train_vit.py --arch deit_small --seed 1
    python train_vit.py --arch resnet50
    python train_vit.py --arch vit_b_16 --scratch      # random init, no pretraining
"""





import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

#Config
DATA_DIR = Path(r"D:\hyper-kvasir-labeled-images-extracted\labeled-images\lower-gi-tract")
POSITIVE_CLASS = "cecum"
MASK_SIZE = 70 #scope guide in bottom left corner needs to be masked out
IMG_SIZE = 224
SPLIT_SEED = 42
BATCH_SIZE = 32
EPOCHS = 20
PATIENCE = 5
WARMUP_EPOCHS = 1
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.05
HEAD_LR_FACTOR = 10
SCRATCH_LR = 5e-4
PRETRAINED_LR = {"resnet50": 1e-4, "vit_b_16": 3e-5, "deit_small": 5e-5}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
OUTPUT_DIR = Path("results" / f"experiment_{time.strftime('%Y%m%d-%H%M%S')}")

#Data

def mask_scope_guide(img):
    """mask out the scope guide in the bottom left corner of the image"""
    img_array = np.array(img)
    img_array[-MASK_SIZE:, :MASK_SIZE, :] = 0
    return Image.fromarray(img_array)


def make_transforms():
    """make sure to mask first so that the augmentations don't move the scope guide someplace other than the left lower corner"""
    train = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.Lambda(mask_scope_guide),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    val = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.Lambda(mask_scope_guide),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

    return train, val

class CecumDataset(Dataset):
    """custom dataset for cecum classification"""
    def __init__(self, paths, labels, tfms):
        self.paths = paths
        self.labels = labels
        self.tfms = tfms

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = self.tfms(img)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        return img, label



