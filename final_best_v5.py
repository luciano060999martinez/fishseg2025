# -*- coding: utf-8 -*-
import os, json, time, random, csv
# Desactiva el chequeo de versión de Albumentations (también en los workers)
os.environ.setdefault("ALBUMENTATIONS_DISABLE_VERSION_CHECK", "1")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from pathlib import Path
from collections import defaultdict
from typing import Optional, Sequence

import numpy as np
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# TensorBoard (fallback si no está instalado)
try:
    from torch.utils.tensorboard import SummaryWriter
    TB_OK = True
except Exception:
    SummaryWriter = None
    TB_OK = False
    print("[WARN] TensorBoard no instalado; instala con: pip install tensorboard")

import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp


# =========================
# CONFIG
# =========================
class CFG:
    # ---- Dataset (ajusta rutas) ----
    DATASET_ROOT = "dataset_cvat/"              # carpeta raíz del export de CVAT
    IMAGES_DIR   = "images"                     # subcarpeta con imágenes
    ANNO_JSON    = "coco_fish/annotations/instances_default.json"  # ruta al JSON
    SPLITS_JSON  = "splits_70_15_15.json"

    # ---- Modelo ----
    MODEL        = "deeplabv3plus"              # "deeplabv3plus" 
    ENCODER_NAME = "resnet50"                   # "resnet50" 
    ENCODER_WEIGHTS = "imagenet"

    # ---- Entrenamiento ----
    IMAGE_SIZE   = (256, 256)
    EPOCHS       = 60
    BATCH_SIZE   = 4
    NUM_WORKERS  = 4
    LR           = 1e-3
    WEIGHT_DECAY = 1e-4
    LR_ENCODER_MULT = 0.1                        # lr más bajo al encoder 

    # ---- Pérdidas ----
    # "ce", "focal", "ce+focal", "ce+tversky", "focal_tversky", "ce+focal+tversky"
    LOSS_TYPE    = "ce+focal+tversky"
    FOCAL_ALPHA  = 0.25
    FOCAL_GAMMA  = 2.0
    TV_ALPHA     = 0.7
    TV_BETA      = 0.3
    TV_GAMMA     = 1.5                            # para focal tversky
    IGNORE_INDEX = 255

    # ---- Logging / Checkpoints ----
    CKPT_DIR     = "checkpoints"
    BEST_CKPT    = "best_miou_V5.pth"              # copia "canonical" (también guarda versión con nombre descriptivo)
    LAST_CKPT    = "last.pth"                    # copia "canonical"
    LOG_DIR      = "runs"
    RUN_NAME     = "fish_deeplab_V5_29_08"

    # ---- Otros ----
    SEED         = 42
    PATIENCE     = 10                             # early stopping por mIoU(val)
    USE_TTA_EVAL = True                           # TTA en val/test

    # ---- Evaluación de train por epoch ----
    # None = eval completo; o un int para acotar batches en train eval y acelerar logging
    TRAIN_EVAL_MAX_BATCHES: Optional[int] = None

    # ---- Métrica para elegir "best" y early stopping ----
    # opciones: "val_mIoU_fg", "val_mIoU_all", "val_Recall_fg", "val_Recall_all"
    SELECTION_METRIC = "val_mIoU_fg"


def cfg_as_dict():
    return {k: getattr(CFG, k) for k in dir(CFG) if k.isupper()}


def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


# =========================
# COCO -> MÁSCARAS
# =========================
def build_class_maps(coco_dict):
    cats = sorted(coco_dict.get("categories", []), key=lambda c: c["id"])
    catid_to_label, label_to_name = {}, {}
    nxt = 1
    for c in cats:
        catid_to_label[c["id"]] = nxt
        label_to_name[nxt] = c.get("name", f"class_{nxt}")
        nxt += 1
    return catid_to_label, label_to_name


def polygons_to_mask(H, W, polygons):
    m = np.zeros((H, W), dtype=np.uint8)
    if not isinstance(polygons, list):
        return m
    for poly in polygons:
        if len(poly) < 6: continue
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        pts = np.round(pts).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    return m


def anns_to_semantic_mask(anns, H, W, catid_to_label, ignore_index=255):
    mask = np.zeros((H, W), dtype=np.uint8)
    for ann in anns:
        if ann.get("iscrowd", 0) == 1:  # ignoramos RLE crowd
            continue
        cid = ann["category_id"]
        if cid not in catid_to_label: continue
        label = catid_to_label[cid]
        seg = ann.get("segmentation", None)
        if isinstance(seg, list):  # polígonos
            m = polygons_to_mask(H, W, seg)
            mask[m == 1] = label
    return mask


# =========================
# DATASET
# =========================
class COCOSegDataset(Dataset):
    def __init__(self, root, images_dir, anno_json, split, splits_json,
                 transforms=None, cache_masks=True, cache_dir="mask_cache"):
        self.root = Path(root)
        self.images_dir = self.root / images_dir
        self.anno_path = self.root / anno_json
        self.split = split
        self.transforms = transforms
        self.cache_masks = cache_masks
        self.cache_dir = self.root / cache_dir
        if cache_masks: self.cache_dir.mkdir(parents=True, exist_ok=True)

        with open(self.anno_path, "r", encoding="utf-8") as f:
            self.coco = json.load(f)

        self.imgs = {im["id"]: im for im in self.coco["images"]}
        self.imgs_list = list(self.imgs.values())
        self.catid_to_label, self.label_to_name = build_class_maps(self.coco)
        self.num_classes = len(self.label_to_name)

        self.anns_by_img = defaultdict(list)
        for ann in self.coco["annotations"]:
            self.anns_by_img[ann["image_id"]].append(ann)

        self.splits_json = self.root / splits_json
        self.split_ids = self._get_or_create_splits()

        print(f"[Dataset/{split}] imgs={len(self.split_ids)}  classes={self.num_classes} -> {self.label_to_name}")

    def _get_or_create_splits(self):
        if self.splits_json.exists():
            with open(self.splits_json, "r", encoding="utf-8") as f:
                splits = json.load(f)
        else:
            set_seed(CFG.SEED)
            all_ids = [im["id"] for im in self.imgs_list]
            random.shuffle(all_ids)
            n = len(all_ids)
            n_tr = int(0.70*n); n_val = int(0.15*n)
            splits = {
                "train": all_ids[:n_tr],
                "val":   all_ids[n_tr:n_tr+n_val],
                "test":  all_ids[n_tr+n_val:]
            }
            with open(self.splits_json, "w", encoding="utf-8") as f:
                json.dump(splits, f, ensure_ascii=False, indent=2)
        return splits[self.split]

    def __len__(self): return len(self.split_ids)

    def _mask_cache_path(self, stem): return self.cache_dir / f"{stem}.png"

    def __getitem__(self, idx):
        img_id = self.split_ids[idx]
        info = self.imgs[img_id]
        file_name = info["file_name"]
        H, W = info["height"], info["width"]

        img_path = self.images_dir / Path(file_name).name   # evita rutas duplicadas
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"No se pudo leer: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.cache_masks:
            cache = self._mask_cache_path(Path(file_name).stem)
            if cache.exists():
                mask = cv2.imread(str(cache), cv2.IMREAD_UNCHANGED)
            else:
                anns = self.anns_by_img.get(img_id, [])
                mask = anns_to_semantic_mask(anns, H, W, self.catid_to_label, CFG.IGNORE_INDEX)
                cv2.imwrite(str(cache), mask)
        else:
            anns = self.anns_by_img.get(img_id, [])
            mask = anns_to_semantic_mask(anns, H, W, self.catid_to_label, CFG.IGNORE_INDEX)

        if self.transforms is not None:
            t = self.transforms(image=image, mask=mask)
            image = t["image"]; mask = t["mask"]
        else:
            image = cv2.resize(image, CFG.IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
            image = torch.from_numpy((image.astype(np.float32)/255.).transpose(2,0,1))
            mask  = torch.from_numpy(mask)

        mask_t = torch.from_numpy(mask.astype(np.int64)) if isinstance(mask, np.ndarray) else mask.long()
        return image, mask_t, file_name


def get_train_tfms():
    h, w = CFG.IMAGE_SIZE
    return A.Compose([
        A.Resize(h, w, interpolation=cv2.INTER_LINEAR),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.25),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(0.05, 0.10, 15, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0, p=0.5),
        A.HueSaturationValue(10, 15, 10, p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
        ToTensorV2(),
    ])

def get_val_tfms():
    h, w = CFG.IMAGE_SIZE
    return A.Compose([
        A.Resize(h, w, interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
        ToTensorV2(),
    ])


# =========================
# PÉRDIDAS
# =========================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, ignore_index=255, reduction="mean"):
        super().__init__()
        self.alpha, self.gamma, self.ignore_index, self.reduction = alpha, gamma, ignore_index, reduction
    def forward(self, logits, target):
        n,c,h,w = logits.shape
        logits = logits.permute(0,2,3,1).reshape(-1,c)
        target = target.view(-1)
        valid  = (target != self.ignore_index)
        logits, target = logits[valid], target[valid]
        if target.numel()==0:
            return logits.sum()*0
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        pt = probs.gather(1, target.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
        loss = - self.alpha * (1-pt)**self.gamma * log_pt
        return loss.mean() if self.reduction=="mean" else loss.sum()

class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, smooth=1e-6, ignore_index=255):
        super().__init__()
        self.alpha, self.beta, self.smooth, self.ignore_index = alpha, beta, smooth, ignore_index
    def forward(self, logits, target):
        N,C,H,W = logits.shape
        valid = (target != self.ignore_index)
        if not valid.any(): return logits.sum()*0
        probs = torch.softmax(logits, dim=1)
        # one-hot seguro (para masks con ignore)
        target_1h = torch.zeros_like(probs).scatter_(1, target.clamp_min(0).unsqueeze(1), 1.0)
        target_1h = target_1h * valid.unsqueeze(1)
        dims = (0,2,3)
        TP = (probs*target_1h).sum(dims)
        FP = (probs*(1-target_1h)).sum(dims)
        FN = ((1-probs)*target_1h).sum(dims)
        tversky = (TP+self.smooth)/(TP+self.alpha*FP+self.beta*FN+self.smooth)
        return 1 - tversky.mean()

class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, gamma=1.5, ignore_index=255):
        super().__init__()
        self.tv = TverskyLoss(alpha,beta,ignore_index=ignore_index)
        self.gamma = gamma
    def forward(self, logits, target):
        tv = self.tv(logits, target)     # = 1 - Tversky
        return torch.pow(tv, self.gamma)

def make_loss(loss_type="ce+focal+tversky"):
    ce = nn.CrossEntropyLoss(ignore_index=CFG.IGNORE_INDEX)
    focal = FocalLoss(CFG.FOCAL_ALPHA, CFG.FOCAL_GAMMA, CFG.IGNORE_INDEX)
    tversky = TverskyLoss(CFG.TV_ALPHA, CFG.TV_BETA, ignore_index=CFG.IGNORE_INDEX)
    focal_tversky = FocalTverskyLoss(CFG.TV_ALPHA, CFG.TV_BETA, CFG.TV_GAMMA, CFG.IGNORE_INDEX)
    if loss_type=="ce": return ce
    if loss_type=="focal": return focal
    if loss_type=="ce+focal": return lambda l,y: ce(l,y) + 0.5*focal(l,y)
    if loss_type=="ce+tversky": return lambda l,y: ce(l,y) + 0.5*tversky(l,y)
    if loss_type=="focal_tversky": return focal_tversky
    if loss_type=="ce+focal+tversky": return lambda l,y: ce(l,y) + 0.5*focal(l,y) + 0.5*tversky(l,y)
    raise ValueError(f"LOSS_TYPE desconocido: {loss_type}")


# =========================
# MÉTRICAS
# =========================
@torch.no_grad()
def confusion_matrix_from_preds(logits, target, num_classes, ignore_index=255):
    preds = torch.argmax(logits, dim=1)  # [N,H,W]
    preds = preds.view(-1); target = target.view(-1)
    mask = target != ignore_index
    preds = preds[mask]; target = target[mask]
    k = (target >= 0) & (target <= num_classes)
    preds = preds[k]; target = target[k]
    cm = torch.bincount(
        target * (num_classes+1) + preds,
        minlength=(num_classes+1)*(num_classes+1)
    ).reshape(num_classes+1, num_classes+1).cpu().numpy()
    return cm

def metrics_from_confmat(cm, exclude_bg=True):
    num_classes = cm.shape[0]-1
    m = cm[1:,1:] if exclude_bg else cm
    TP = np.diag(m).astype(np.float64)
    FP = np.sum(m,axis=0)-TP
    FN = np.sum(m,axis=1)-TP
    iou = TP/(TP+FP+FN+1e-12)
    rec = TP/(TP+FN+1e-12)
    return {"iou_per_class": iou, "recall_per_class": rec,
            "mIoU": float(np.nanmean(iou)), "mRecall": float(np.nanmean(rec))}


def _sanitize_tag(s: str) -> str:
    return "".join([c.lower() if c.isalnum() else "_" for c in s]).strip("_")


# =========================
# TTA & EVALUATE
# =========================
@torch.no_grad()
def predict_tta(model, images):
    logits = model(images)
    logits_f = model(torch.flip(images, dims=[3]))
    logits_f = torch.flip(logits_f, dims=[3])
    return (logits + logits_f)/2

@torch.no_grad()
def evaluate(model, loader, device, num_classes, loss_fn=None, use_tta=False, max_batches: Optional[int]=None):
    """Devuelve (metrics_fg, metrics_all, avg_loss, confmat_sin_fondo)"""
    model.eval()
    total_cm_all = np.zeros((num_classes+1, num_classes+1), dtype=np.int64)
    val_loss, nb = 0.0, 0
    for bi, (images, masks, _) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)
        logits = predict_tta(model, images) if use_tta else model(images)
        if loss_fn is not None:
            val_loss += float(loss_fn(logits, masks).item()); nb += 1
        cm = confusion_matrix_from_preds(logits, masks, num_classes=num_classes, ignore_index=CFG.IGNORE_INDEX)
        total_cm_all += cm
        if max_batches is not None and (bi+1) >= max_batches:
            break
    fg = metrics_from_confmat(total_cm_all, True)
    allm = metrics_from_confmat(total_cm_all, False)
    return fg, allm, (val_loss/max(1,nb) if nb else None), total_cm_all[1:,1:]  # sin fondo


# =========================
# ENTRENAMIENTO
# =========================
def get_model(num_classes_plus_bg):
    if CFG.MODEL.lower() in ["deeplab", "deeplabv3plus", "deeplabv3+"]:
        model = smp.DeepLabV3Plus(
            encoder_name=CFG.ENCODER_NAME,
            encoder_weights=CFG.ENCODER_WEIGHTS,
            in_channels=3,
            classes=num_classes_plus_bg
        )
    elif CFG.MODEL.lower() in ["unet++", "unetpp", "unetplusplus"]:
        model = smp.UnetPlusPlus(
            encoder_name=CFG.ENCODER_NAME,
            encoder_weights=CFG.ENCODER_WEIGHTS,
            in_channels=3,
            classes=num_classes_plus_bg
        )
    else:
        raise ValueError("CFG.MODEL inválido")
    return model


def main():
    # --- Setup ---
    set_seed(CFG.SEED)
    assert torch.cuda.is_available(), "CUDA no disponible."
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[INFO] GPU: {gpu_name}")

    # --- Transforms & Datasets ---
    train_tfms, val_tfms = get_train_tfms(), get_val_tfms()
    ds_train = COCOSegDataset(CFG.DATASET_ROOT, CFG.IMAGES_DIR, CFG.ANNO_JSON, "train", CFG.SPLITS_JSON, train_tfms, True)
    ds_val   = COCOSegDataset(CFG.DATASET_ROOT, CFG.IMAGES_DIR, CFG.ANNO_JSON, "val",   CFG.SPLITS_JSON, val_tfms,   True)
    ds_test  = COCOSegDataset(CFG.DATASET_ROOT, CFG.IMAGES_DIR, CFG.ANNO_JSON, "test",  CFG.SPLITS_JSON, val_tfms,   True)
    K = ds_train.num_classes
    class_names = [ds_train.label_to_name[i] for i in range(1, K+1)]
    class_tags  = [_sanitize_tag(n) for n in class_names]
    print(f"[INFO] Clases (sin fondo): {K} -> {ds_train.label_to_name}")

    use_cuda = True
    train_loader = DataLoader(ds_train, batch_size=CFG.BATCH_SIZE, shuffle=True,
                              num_workers=CFG.NUM_WORKERS, pin_memory=use_cuda, drop_last=True)
    val_loader   = DataLoader(ds_val,   batch_size=CFG.BATCH_SIZE, shuffle=False,
                              num_workers=CFG.NUM_WORKERS, pin_memory=use_cuda)
    test_loader  = DataLoader(ds_test,  batch_size=CFG.BATCH_SIZE, shuffle=False,
                              num_workers=CFG.NUM_WORKERS, pin_memory=use_cuda)

    # --- Modelo ---
    model = get_model(K+1).to(device)

    # LR diferenciado (encoder más bajo)
    params = [
        {"params": model.encoder.parameters(),          "lr": CFG.LR * CFG.LR_ENCODER_MULT},
        {"params": model.decoder.parameters(),          "lr": CFG.LR},
    ]
    if hasattr(model, "segmentation_head"):
        params.append({"params": model.segmentation_head.parameters(), "lr": CFG.LR})
    optimizer = torch.optim.AdamW(params, weight_decay=CFG.WEIGHT_DECAY)

    # Scheduler polynomial (como original)
    lambda_poly = lambda epoch: (1 - epoch / float(max(1, CFG.EPOCHS))) ** 0.9
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_poly)

    # --- Pérdida + AMP ---
    loss_fn = make_loss(CFG.LOSS_TYPE)
    scaler  = torch.amp.GradScaler("cuda")

    # --- Logging (paths) ---
    os.makedirs(CFG.CKPT_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_tag = f"{CFG.RUN_NAME}_{stamp}"
    log_dir = os.path.join(CFG.LOG_DIR, run_tag)
    os.makedirs(log_dir, exist_ok=True)

    # Meta de la corrida
    run_meta = {
        "gpu": gpu_name,
        "config": cfg_as_dict(),
        "num_images": {"train": len(ds_train), "val": len(ds_val), "test": len(ds_test)},
        "classes": {str(i): name for i, name in ds_train.label_to_name.items()}
    }
    with open(os.path.join(log_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

    writer = SummaryWriter(log_dir) if TB_OK else None

    # CSV principal (por epoch)
    hist_csv = os.path.join(log_dir, "history.csv")
    with open(hist_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "epoch",
            # train
            "train_loss","train_mIoU_fg","train_Recall_fg","train_mIoU_all","train_Recall_all",
            # val
            "val_loss","val_mIoU_fg","val_Recall_fg","val_mIoU_all","val_Recall_all",
            # lrs + rendimiento
            "lr_enc","lr_dec","secs","img_s"
        ])

    # CSV por-clase
    per_class_csv = os.path.join(log_dir, "per_class_metrics.csv")
    per_class_header = ["epoch"]
    for tag in class_tags:
        per_class_header += [f"train_IoU_{tag}", f"train_Recall_{tag}"]
    for tag in class_tags:
        per_class_header += [f"val_IoU_{tag}", f"val_Recall_{tag}"]
    with open(per_class_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(per_class_header)

    # --- Loop ---
    best_score, wait = -1.0, 0
    best_epoch = -1
    print(f"[DEBUG] batches/epoch: {len(train_loader)}  imgs/epoch: {len(train_loader)*CFG.BATCH_SIZE}")
    for epoch in range(1, CFG.EPOCHS+1):
        t0 = time.time()
        # train
        model.train()
        run_loss, nb, seen = 0.0, 0, 0
        for images, masks, _ in train_loader:
            images = images.to(device, non_blocking=True)
            masks  = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images)
                loss   = loss_fn(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            run_loss += float(loss.item()); nb += 1
            seen += images.size(0)

        train_loss = run_loss / max(1, nb)

        # EVALUACIÓN: train (rápida/ completa) y val
        metrics_tr_fg, metrics_tr_all, _, cm_tr = evaluate(
            model, train_loader, device, K, loss_fn=None, use_tta=False, max_batches=CFG.TRAIN_EVAL_MAX_BATCHES
        )
        metrics_vl_fg, metrics_vl_all, val_loss, cm_vl = evaluate(
            model, val_loader, device, K, loss_fn=loss_fn, use_tta=CFG.USE_TTA_EVAL
        )

        # Métricas agregadas
        tr_miou_fg, tr_rec_fg = metrics_tr_fg["mIoU"], metrics_tr_fg["mRecall"]
        tr_miou_all, tr_rec_all = metrics_tr_all["mIoU"], metrics_tr_all["mRecall"]
        vl_miou_fg, vl_rec_fg = metrics_vl_fg["mIoU"], metrics_vl_fg["mRecall"]
        vl_miou_all, vl_rec_all = metrics_vl_all["mIoU"], metrics_vl_all["mRecall"]

        # --- Selección de métrica para best/early stopping
        if   CFG.SELECTION_METRIC == "val_mIoU_fg":   current_score = vl_miou_fg
        elif CFG.SELECTION_METRIC == "val_mIoU_all":  current_score = vl_miou_all
        elif CFG.SELECTION_METRIC == "val_Recall_fg": current_score = vl_rec_fg
        elif CFG.SELECTION_METRIC == "val_Recall_all":current_score = vl_rec_all
        else: current_score = vl_miou_fg  # fallback

        # Guardado de checkpoints (last + best con nombre descriptivo)
        ckpt = {
            "epoch": epoch, "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(), "miou_fg": vl_miou_fg,
            "config": cfg_as_dict(), "label_to_name": ds_train.label_to_name
        }
        # Last "canonical" + last con nombre
        torch.save(ckpt, os.path.join(CFG.CKPT_DIR, CFG.LAST_CKPT))
        last_named = os.path.join(CFG.CKPT_DIR, f"last_{run_tag}_e{epoch:03d}.pth")
        torch.save(ckpt, last_named)

        star = " "
        if current_score > best_score:
            best_score = current_score; wait = 0; best_epoch = epoch
            torch.save(ckpt, os.path.join(CFG.CKPT_DIR, CFG.BEST_CKPT))  # copia canonical
            # copia descriptiva
            best_named = os.path.join(CFG.CKPT_DIR, f"best_{run_tag}_{CFG.SELECTION_METRIC}_{best_score:.4f}_e{epoch:03d}.pth")
            torch.save(ckpt, best_named)
            star = "*"
        else:
            wait += 1

        scheduler.step()
        dt = time.time() - t0
        img_s = seen/max(dt,1e-6)

        # LRs
        lr_enc = optimizer.param_groups[0]['lr']
        lr_dec = optimizer.param_groups[1]['lr'] if len(optimizer.param_groups) > 1 else lr_enc

        # Print status (consola mínima)
        print(f"[Epoch {epoch:03d}] "
              f"train_loss={train_loss:.4f} | "
              f"train(mIoU_fg={tr_miou_fg:.4f}, Rec_fg={tr_rec_fg:.4f}) | "
              f"val_loss={val_loss:.4f} | "
              f"val(mIoU_fg={vl_miou_fg:.4f}, Rec_fg={vl_rec_fg:.4f}) | "
              f"{CFG.SELECTION_METRIC}={current_score:.4f} | "
              f"lr_enc={lr_enc:.6f} | lr_dec={lr_dec:.6f} | {dt:.1f}s | {img_s:.1f} img/s {star}")

        # CSV principal
        with open(hist_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch,
                f"{train_loss:.6f}", f"{tr_miou_fg:.6f}", f"{tr_rec_fg:.6f}", f"{tr_miou_all:.6f}", f"{tr_rec_all:.6f}",
                f"{val_loss:.6f}",   f"{vl_miou_fg:.6f}", f"{vl_rec_fg:.6f}", f"{vl_miou_all:.6f}", f"{vl_rec_all:.6f}",
                f"{lr_enc:.8f}", f"{lr_dec:.8f}", f"{dt:.3f}", f"{img_s:.2f}"
            ])

        # CSV por-clase (sin fondo) - train y val
        tr_iou_pc, tr_rec_pc = metrics_tr_fg["iou_per_class"], metrics_tr_fg["recall_per_class"]
        vl_iou_pc, vl_rec_pc = metrics_vl_fg["iou_per_class"], metrics_vl_fg["recall_per_class"]
        row_pc = [epoch] + [f"{v:.6f}" for v in tr_iou_pc] + [f"{v:.6f}" for v in tr_rec_pc] \
                         + [f"{v:.6f}" for v in vl_iou_pc] + [f"{v:.6f}" for v in vl_rec_pc]
        with open(per_class_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row_pc)

        # TensorBoard (solo scalars)
        if writer:
            # Train
            writer.add_scalar("Train/Loss", train_loss, epoch)
            writer.add_scalar("Train/mIoU_fg", tr_miou_fg, epoch)
            writer.add_scalar("Train/Recall_fg", tr_rec_fg, epoch)
            writer.add_scalar("Train/mIoU_all", tr_miou_all, epoch)
            writer.add_scalar("Train/Recall_all", tr_rec_all, epoch)
            # Val
            writer.add_scalar("Val/Loss", val_loss, epoch)
            writer.add_scalar("Val/mIoU_fg", vl_miou_fg, epoch)
            writer.add_scalar("Val/Recall_fg", vl_rec_fg, epoch)
            writer.add_scalar("Val/mIoU_all", vl_miou_all, epoch)
            writer.add_scalar("Val/Recall_all", vl_rec_all, epoch)
            # LR
            writer.add_scalar("LR/encoder", lr_enc, epoch)
            writer.add_scalar("LR/decoder", lr_dec, epoch)
            # Métrica de selección
            writer.add_scalar("Val/SelectionMetric", float(current_score), epoch)

        # Early stopping
        if wait >= CFG.PATIENCE:
            print("[INFO] Early stopping por falta de mejora en métrica de selección.")
            break

    if writer:
        writer.flush()

    # --- Test con mejor ckpt ---
    best_path = os.path.join(CFG.CKPT_DIR, CFG.BEST_CKPT)
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        print(f"[INFO] Cargado BEST (época {ckpt.get('epoch','?')}, val_mIoU_fg={ckpt.get('miou_fg','?')})")
    else:
        print("[WARN] No se encontró BEST_CKPT; se evalúa el modelo actual.")

    mfg, mall, _, cm_ts = evaluate(model, test_loader, device, K, loss_fn=None, use_tta=CFG.USE_TTA_EVAL)

    # --- Log final de TEST ---
    test_summary = {
        "test_mIoU_fg": mfg["mIoU"], "test_Recall_fg": mfg["mRecall"],
        "test_mIoU_all": mall["mIoU"], "test_Recall_all": mall["mRecall"],
        "best_epoch": best_epoch, "best_selection_metric": float(best_score),
        "selection_metric_name": CFG.SELECTION_METRIC
    }
    print("\n=== Resultados en TEST ===")
    print(f"mIoU (sin fondo): {mfg['mIoU']:.4f} | Recall (sin fondo): {mfg['mRecall']:.4f}")
    print(f"mIoU (con fondo): {mall['mIoU']:.4f} | Recall (con fondo): {mall['mRecall']:.4f}")
    print("\nIoU por clase (sin fondo):")
    for i, iou in enumerate(mfg["iou_per_class"], start=1):
        name = ds_train.label_to_name.get(i, f"class_{i}")
        print(f"  [{i}] {name:12s}: IoU={iou:.4f}")
    print("\nRecall por clase (sin fondo):")
    for i, rec in enumerate(mfg["recall_per_class"], start=1):
        name = ds_train.label_to_name.get(i, f"class_{i}")
        print(f"  [{i}] {name:12s}: Recall={rec:.4f}")

    # Guardar en CSV principal un bloque final de test
    with open(hist_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["FINAL_TEST","-","-","-","-","-","-","-","-","-","-","-","-","-","-"])
        w.writerow([
            "test",
            "-", "-", "-", "-", "-",
            "-", f"{mfg['mIoU']:.6f}", f"{mfg['mRecall']:.6f}", f"{mall['mIoU']:.6f}", f"{mall['mRecall']:.6f}",
            "-", "-", "-", "-"
        ])

    # CSV por-clase: fila final "test" (duplicamos estructura de val para mantener columnas)
    test_row = ["test"]
    test_row += [f"{v:.6f}" for v in mfg["iou_per_class"]] + [f"{v:.6f}" for v in mfg["recall_per_class"]]
    test_row += [f"{v:.6f}" for v in mfg["iou_per_class"]] + [f"{v:.6f}" for v in mfg["recall_per_class"]]
    per_class_csv = os.path.join(log_dir, "per_class_metrics.csv")
    with open(per_class_csv, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(test_row)

    # JSON + TXT resumen
    with open(os.path.join(log_dir, "final_test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(log_dir, "metrics_summary.txt"), "w", encoding="utf-8") as f:
        f.write("=== FINAL TEST SUMMARY ===\n")
        for k, v in test_summary.items():
            f.write(f"{k}: {v}\n")

    # TensorBoard: resultados finales de test
    if writer:
        # Scalars generales
        writer.add_scalar("Test/mIoU_fg", mfg["mIoU"], best_epoch if best_epoch>0 else CFG.EPOCHS)
        writer.add_scalar("Test/Recall_fg", mfg["mRecall"], best_epoch if best_epoch>0 else CFG.EPOCHS)
        writer.add_scalar("Test/mIoU_all", mall["mIoU"], best_epoch if best_epoch>0 else CFG.EPOCHS)
        writer.add_scalar("Test/Recall_all", mall["mRecall"], best_epoch if best_epoch>0 else CFG.EPOCHS)
        # por-clase (sin imágenes)
        for i, (iou, rec) in enumerate(zip(mfg["iou_per_class"], mfg["recall_per_class"]), start=1):
            tag = class_tags[i-1]
            writer.add_scalar(f"Test/IoU/{tag}", float(iou), best_epoch if best_epoch>0 else CFG.EPOCHS)
            writer.add_scalar(f"Test/Recall/{tag}", float(rec), best_epoch if best_epoch>0 else CFG.EPOCHS)
        writer.flush()
        writer.close()

    print(f"\n[LOG] TensorBoard: {log_dir}\n    Ejecuta: tensorboard --logdir runs --bind_all")


if __name__ == "__main__":
    main()
