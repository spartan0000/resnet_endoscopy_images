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


def load_split():
    exts = {".jpg", ".jpeg", ".png"}
    paths = sorted(p for p in DATA_DIR.rglob("*") if p.suffix.lower() in exts)
    labels = [int(p.parent.name == POSITIVE_CLASS) for p in paths]
    return train_test_split(paths, labels, test_size=0.2, random_state=SPLIT_SEED, stratify=labels)


#models

def build_model(arch, pretrained=True):
    if arch == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.resnet50(weights=w)
        m.fc = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 1))
        return m, m.fc, [m.layer4[1], m.layer4[2]]
    if arch == "vit_b_16":
        w = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.vit_b_16(weights=w)
        m.heads.head = nn.Linear(768,1)
        return m, m.heads, list(m.encoder.layers[-4:]) + [m.encoder.ln]

    if arch == "deit_small":
        import timm
        m = timm.create_model("deit_small_patch16_224", pretrained=pretrained, num_classes=1)
        return m, m.head, list(m.blocks[-1:]) + [m.norm]
    raise ValueError(arch)

def set_trainable(model, head, tail, pretrained):
    if not pretrained: #randomly initialized model, train all layers 
        return
    for p in model.parameters(): #freezes all layers
        p.requires_grad = False
    for mod in tail + [head]: #unfreezes the last blocks that build_model returns plus final LayerNorm for the ViT or layer 4.1 and 4.2 for Resnet and adds the head
        for p in mod.parameters():
            p.requires_grad = True

def set_train_mode(model):
    """model.train() sets all layers to train mode, but we want to keep frozen Batchnorm layers from updating their running stats"""
    #doesn't matter for ViT and DeiT since they use LayerNorm.  this is for Resnet and mostly for comparison since ViT and DeiT don't have batchnorm
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()



#Eval

@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp):
    model.eval()
    losses, probs, ys = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(device_type=device,enabled=use_amp):
            logits = model(x).squeeze(1)
        losses.append(criterion(logits.float(), y).item() * len(y))
        probs.append(torch.sigmoid(logits.float()).cpu())
        ys.append(y.cpu())

    probs, ys = torch.cat(probs).numpy(), torch.cat(ys).numpy()
    pred = probs >= 0.5
    pos, neg = ys == 1, ys == 0
    return {
        "loss": sum(losses) / len(ys),
        "auc": float(roc_auc_score(ys, probs)),
        "sensitivity": float(pred[pos].mean()),
        "specificity": float((~pred[neg]).mean()),
    }


#main

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="vit_b_16", choices=list(PRETRAINED_LR))
    ap.add_argument("--scratch", action="store_true", help="random init instead of ImageNet")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--workers", type=int, default=4) #in Jupyter, set to 0 to avoid issues with multiprocessing
    args = ap.parse_args()

    pretrained = not args.scratch
    tag = f"{args.arch}_{'pre' if pretrained else 'scratch'}_seed{args.seed}"
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" 
    print(f"{tag} using {device}")


    #data

    train_paths, val_paths, train_labels, val_labels = load_split()
    train_tfm, val_tfm = make_transforms()

    counts = np.bincount(train_labels)
    sample_w = [1.0/counts[l] for l in train_labels]
    sampler = WeightedRandomSampler(sample_w, num_samples=len(train_labels), replacement=True)
    train_loader = DataLoader(CecumDataset(train_paths, train_labels, train_tfm), batch_size=BATCH_SIZE, sampler=sampler, num_workers=args.workers, pin_memory=use_amp)
    val_loader = DataLoader(CecumDataset(val_paths, val_labels, val_tfm), batch_size=BATCH_SIZE, shuffle=False, num_workers=args.workers, pin_memory=use_amp)
    print(f"train {len(train_paths)} (pos {counts[1]}), val {len(val_paths)} (pos {sum(val_labels)})")

    #model and optimizer

    model, head, tail = build_model(args.arch, pretrained=pretrained)
    set_trainable(model, head, tail, pretrained=pretrained)
    model.to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"trainable parameters: {n_train/1e6:.1f}M of {sum(p.numel() for p in model.parameters())/1e6:.1f}M total")

    lr = PRETRAINED_LR[args.arch] if pretrained else SCRATCH_LR
    head_ids = {id(p) for p in head.parameters()}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) in head_ids]
    body_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    mult = HEAD_LR_FACTOR if pretrained else 1
    opt = torch.optim.AdamW([{"params": head_params, "lr":lr*mult}, {"params": body_params, "lr":lr}], weight_decay=WEIGHT_DECAY)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    criterion = nn.BCEWithLogitsLoss()
    warmup_steps = len(train_loader) * WARMUP_EPOCHS

    #train  
    best, best_epoch, step = None, -1, 0
    OUTPUT_DIR.mkdir(exist_ok=True)
    for epoch in range(args.epochs):
        set_train_mode(model)
        t0, run_loss = time.time(), 0
        for x, y in train_loader:
            if step < warmup_steps:
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * (step+1) / warmup_steps
                step += 1
                x, y = x.to(device), y.to(device)
                y_smooth = y * (1 - LABEL_SMOOTHING) + 0.5 * LABEL_SMOOTHING
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device, enabled=use_amp):
                    logits = model(x).squeeze(1)
                loss = criterion(logits.float(), y_smooth)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                run_loss += loss.item() * len(y)

            m = evaluate(model, val_loader, criterion, device, use_amp)
            if step >= warmup_steps:
                plateau.step(m["loss"])
            print(f"ep {epoch+1:02d} train_loss {run_loss/len(train_paths):.4f} | val_loss {m['loss']:.4f} "
              f"auc {m['auc']:.4f} sens {m['sensitivity']:.3f} spec {m['specificity']:.3f} "
              f"| {time.time()-t0:.0f}s")


            if best is None or m["auc"] > best:
                best, best_epoch = m["auc"], epoch
                torch.save(model.state_dict(), OUTPUT_DIR / f"{tag}_best.pt")
            elif epoch + 1 - best_epoch >= PATIENCE:
                print(f"Early stop at epoch {epoch+1} (best epoch {best_epoch+1})")
                break
        best.update(tag=tag, best_epoch=best_epoch, arch=args.arch, pretrained=pretrained,
                seed=args.seed, trainable_params=n_train)
        (OUTPUT_DIR / f"{tag}.json").write_text(json.dumps(best, indent=2))
        print("best:", best)


if __name__ == "__main__":
    main()