#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLO26x V19: full-data V15 plus small-object position supervision.

The 2,000-image V15 five-channel recipe, EQLv2, optimizer, augmentations,
Depth cap, 150 epochs, val=False, and formal last.pt are retained. V18's
CriticalBandBboxLoss remains present only at alpha=0, which is exactly the
original bbox loss. The sole intended training change is a small training-only
P3 center-heatmap objective on the one-to-many classification logits.

The heatmap uses only official training labels after augmentation. It adds no
inference module, does not change the one-to-one assignment, and does not use
the unlabeled test images for training. It is an adaptation of position
supervision, not a reproduction of the full FIDP architecture.

This script never installs packages or downloads weights. With no action flag
it only audits inputs. Training starts only with --run or --smoke-run and
requires CUDA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


# === 适配本项目（原 /root/autodl-tmp/... 服务器路径改为本项目布局） ===
# 脚本所在目录即 V19 工程根（训练缓存、runs、.config 都落在此处）。
PROJECT_ROOT = Path(__file__).resolve().parent
# 官方训练集：本项目 input/train 下 visible / infrared / depth / labels 各 2000。
SOURCE_ROOT = Path(os.environ.get("V21_DATA_ROOT", r"d:/算法精英大赛——面向城市场景的多模态目标检测/input/train"))
VISIBLE_ROOT = SOURCE_ROOT / "visible"
INFRARED_ROOT = SOURCE_ROOT / "infrared"
DEPTH_SOURCE_ROOT = SOURCE_ROOT / "depth"
SOURCE_LABEL_ROOT = SOURCE_ROOT / "labels"  # 原服务器为 new_labels_2000，本项目统一为 labels
# 本版预处理缓存（无损 BGRI PNG + 反深度 PNG）落在 V19 工程目录下。
PREPARED_ROOT = PROJECT_ROOT / "prepared" / "full_bgri_png"
PREPARED_IMAGE_ROOT = PREPARED_ROOT / "images" / "train"
PREPARED_LABEL_ROOT = PREPARED_ROOT / "labels" / "train"
DEPTH_PREPARED_ROOT = PREPARED_ROOT / "depth"
V15_DATA_YAML = PREPARED_ROOT / "full_data.yaml"
RUNTIME_PREPARED_ROOT = PROJECT_ROOT / "prepared_view"
RUNTIME_IMAGE_ROOT = RUNTIME_PREPARED_ROOT / "images" / "train"
RUNTIME_LABEL_ROOT = RUNTIME_PREPARED_ROOT / "labels" / "train"
DATA_YAML = RUNTIME_PREPARED_ROOT / "full_data.yaml"
# 初始权重 Objects365-v1 预训练：需自行放置到下列路径（服务器路径见 README）。
# 也可通过命令行 --weights 覆盖。
DEFAULT_WEIGHTS = Path(os.environ.get("V21_WEIGHTS", r"d:/算法精英大赛——面向城市场景的多模态目标检测/weights/yolo26x_objv1_150.pt"))
DEFAULT_PROJECT = PROJECT_ROOT / "runs" / "full"
EXPECTED_ULTRALYTICS = "8.4.134"
EXPECTED_WEIGHT_SHA256 = "edb117f1698c6f7b0b2c0a2ca51e2ba6ddb47445cfb930283e04a915ce5d9eed"
EXPECTED_IMAGES = 2000
EXPECTED_BOXES = 15195
EXPECTED_CLASS_COUNTS = (5549, 135, 3020, 641, 788, 666, 1949, 95, 1835, 282, 208, 27)
CLASS_NAMES = (
    "person",
    "boat",
    "animal",
    "seat",
    "sign",
    "bicycle",
    "car",
    "ball",
    "light",
    "garbagecan",
    "uav",
    "tricycle",
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DATA_SCHEMA = "aic2026-yolo26-v15-bgri-depth-cap001"
RECIPE_SCHEMA = "aic2026-yolo26-v21-mmstem-p3-g005"
DEPTH_MM_MIN = 300.0
DEPTH_MM_MAX = 19999.0
DEPTH_COMPRESSED_SCALE = 20000.0 / 255.0
LOCFOCUS_ALPHA = 0.0
LOCFOCUS_TAU = 0.04
LOCFOCUS_LOW_IOU = 0.50
LOCFOCUS_HIGH_IOU = 0.85
LOCFOCUS_SMALL_SIDE = 32.0
LOCFOCUS_MEDIUM_SIDE = 96.0
LOCFOCUS_MAX_MEAN = 1.08
LOCFOCUS_RUNTIME_ALPHA = LOCFOCUS_ALPHA
SMALLPOS_GAIN = 0.05
SMALLPOS_MAX_SIDE = 32.0
SMALLPOS_RUNTIME_GAIN = SMALLPOS_GAIN


for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    try:
        _valid = int(os.environ.get(_variable, "0")) > 0
    except ValueError:
        _valid = False
    if not _valid:
        os.environ[_variable] = "8"

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("PYTHONNOUSERSITE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".config"))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

_VENDOR_ROOT = Path(__file__).resolve().parent / "_vendor"
if _VENDOR_ROOT.is_dir():
    sys.path.insert(0, str(_VENDOR_ROOT))

import cv2
import numpy as np
import torch
# Use the filesystem-based shared-memory strategy for DataLoader workers instead of
# POSIX /dev/shm.  The training instance's /dev/shm is tiny, so multi-worker loading
# otherwise crashes with "rebuild_storage_fd".  This lets us use --workers > 0 for
# parallel data prefetching (big training-speed win) without OOMing /dev/shm.
try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:  # pragma: no cover - strategy already set / unsupported
    pass
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from smallpos import p3_smallpos_loss, self_test as smallpos_self_test
# 分模态提取 + 显式特征融合 stem（三分支独立卷积 + concat1x1/SE 融合）
from mmstem import (
    MultiModalStem,
    stem_input_channels,
    stem_depth_ratio,
    project_depth_stem,
)


def patch_4ch_loading() -> None:
    """Force Ultralytics BaseDataset to preserve the fourth PNG channel."""
    from ultralytics.data.base import BaseDataset

    if getattr(BaseDataset, "_aic2026_four_channel_patch", False):
        return
    original_init = BaseDataset.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        if int(getattr(self, "channels", 3)) >= 4:
            self.cv2_flag = cv2.IMREAD_UNCHANGED

    BaseDataset.__init__ = patched_init
    BaseDataset._aic2026_four_channel_patch = True
    print("[patch] BaseDataset: channels>=4 -> IMREAD_UNCHANGED")


def patch_depth_channel() -> None:
    """Append the prepared Depth plane after Ultralytics loads a BGRI PNG."""
    from ultralytics.data.base import BaseDataset

    if getattr(BaseDataset, "_aic2026_depth_patch", False):
        return
    original_load = BaseDataset.load_image

    def patched_load(self, *args, **kwargs):
        out = original_load(self, *args, **kwargs)
        if isinstance(out, tuple):
            image, rest = out[0], out[1:]
        else:
            image, rest = out, ()
        if image is not None and image.ndim == 3 and image.shape[2] == 4:
            index = args[0] if args else kwargs.get("i", 0)
            stem = Path(self.im_files[int(index)]).stem
            depth_path = DEPTH_PREPARED_ROOT / f"{stem}.png"
            plane = cv_imdecode(depth_path, cv2.IMREAD_UNCHANGED)
            if plane.ndim != 2 or plane.dtype != np.uint8:
                raise RuntimeError(
                    f"Invalid prepared Depth plane {depth_path}: {plane.shape} {plane.dtype}"
                )
            if plane.shape != image.shape[:2]:
                plane = cv2.resize(
                    plane, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
                )
            image = np.concatenate((image, plane[:, :, None]), axis=2)
        return (image,) + rest if rest else image

    BaseDataset.load_image = patched_load
    BaseDataset._aic2026_depth_patch = True
    print(f"[patch] Depth appended as channel 5 from {DEPTH_PREPARED_ROOT}")


# The patch must be installed before importing YOLO/DetectionTrainer.
patch_4ch_loading()
patch_depth_channel()

from ultralytics import YOLO, __version__ as ultralytics_version
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss, E2ELoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou

# --- MultiModalStem training fix -------------------------------------------------
# Ultralytics 8.4.134 ``YOLO.train`` calls ``trainer.get_model(weights=self.model,
# cfg=self.model.yaml)`` *before* ``trainer.train()``.  Because our stem is a custom
# ``MultiModalStem`` (state-dict keys are ``rgb_conv`` / ``ir_conv`` / ``depth_conv``,
# never ``model.0.conv``), rebuilding a fresh model from the original yaml (``cfg``)
# and then loading the converted state_dict fails with ``KeyError: 'model.0.conv.weight'``.
# When ``weights`` is already an ``nn.Module`` (the converted in-memory model), return
# it directly instead of rebuilding from ``cfg``.  This is exactly what the official
# "load a model instance" path intends and keeps the MultiModalStem intact.
from ultralytics.models.yolo.detect.train import DetectionTrainer as _DetectionTrainer

# --- MultiModalStem training fix -------------------------------------------------
# Ultralytics' ``DetectionTrainer.get_model`` builds the model from the *data* config
# with the CORRECT number of classes (``self.data["nc"]``, e.g. 12) and channels
# (``self.data["channels"]``, e.g. 5), then loads the pretrained weights and remaps
# the classification head by class name.  We let that happen (so the head matches our
# 12-class dataset and the backbone is transferred), then swap the plain 5-ch Conv
# stem that ultralytics builds for our MultiModalStem -- which is initialized from the
# original 3-ch pretrained stem (RGB/IR/Depth split).  This avoids both the earlier
# ``KeyError: 'model.0.conv.weight'`` (rebuilding from the original yaml) and the stale
# ``nc`` head problem (the pretrained YOLO26x weights are Obj365, 365 classes).
#
# To trigger the correct rebuild, main() points ``yolo.model`` at the original weights
# ``.pt`` path (instead of the in-memory instance) before ``YOLO.train()``, and stashes
# the already-built MultiModalStem module here for injection.
MMSTEM_CONVERTED_STEM = None
# Original pretrained checkpoint (dict) and model yaml (dict).  The patched get_model
# rebuilds the model from these regardless of what Ultralytics passes in ``weights`` /
# ``cfg`` (which can be the stale 365-class in-memory instance or a confusing config
# object), so the head is always rebuilt for the data's nc (12) / channels (5).
MMSTEM_ORIGINAL_CKPT = None
MMSTEM_ORIGINAL_YAML = None

_orig_get_model = _DetectionTrainer.get_model


def _mmstem_get_model(self, weights=None, cfg=None, verbose=True):
    # Build the model with the data's class count (``self.data["nc"]``, 12) and channels
    # (``self.data["channels"]``, 5) -- this rebuilds the detection head for 12 classes
    # and keeps the Obj365 backbone architecture.  We pass ``weights=None`` so the
    # upstream get_model does NOT call model.load yet.
    model = _orig_get_model(self, weights=None, cfg=MMSTEM_ORIGINAL_YAML, verbose=verbose)
    # Inject the MultiModalStem BEFORE model.load.  This makes the model's state_dict
    # contain ``model.0.rgb_conv/ir_conv/depth_conv.*`` instead of ``model.0.conv.weight``,
    # so model.load()'s "first_conv" reuse branch (which assumes a plain 5-ch Conv stem)
    # is skipped and intersect_dicts leaves the stem untouched (our weights, initialized
    # from the original 3-ch pretrained stem, are preserved).  Backbone and regression
    # head are transferred from the checkpoint; the cls head (365 vs 12) is excluded and
    # remains correctly initialized for 12 classes.
    if MMSTEM_CONVERTED_STEM is not None:
        model.model[0] = MMSTEM_CONVERTED_STEM
        model.yaml["ch"] = 5
    if MMSTEM_ORIGINAL_CKPT is not None:
        model.load(MMSTEM_ORIGINAL_CKPT)
    return model


_DetectionTrainer.get_model = _mmstem_get_model


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes(payload)
    temporary.replace(path)


def atomic_json(path: Path, payload: Any) -> None:
    atomic_bytes(path, json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))


def index_files(folder: Path, extensions: set[str]) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing required directory: {folder}")
    indexed: dict[str, Path] = {}
    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        if path.stem in indexed:
            raise ValueError(f"Duplicate stem {path.stem!r} in {folder}")
        indexed[path.stem] = path.resolve()
    return indexed


def cv_imdecode(path: Path, flag: int) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, flag) if encoded.size else None
    if image is None:
        raise ValueError(f"OpenCV failed to decode: {path}")
    return image


def build_bgri(visible_path: Path, infrared_path: Path) -> np.ndarray:
    """Implement the document's unique BGR+IR convention exactly."""
    bgr = cv_imdecode(visible_path, cv2.IMREAD_COLOR)
    ir3 = cv_imdecode(infrared_path, cv2.IMREAD_COLOR)
    if bgr.shape[:2] != ir3.shape[:2]:
        raise ValueError(
            f"Spatial mismatch for {visible_path.stem}: visible={bgr.shape[:2]}, infrared={ir3.shape[:2]}"
        )
    ir_gray = cv2.cvtColor(ir3, cv2.COLOR_BGR2GRAY)
    image = np.concatenate((bgr, ir_gray[..., None]), axis=2)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 4:
        raise RuntimeError(f"Invalid BGRI image for {visible_path.stem}: {image.shape}, {image.dtype}")
    return np.ascontiguousarray(image)


def encode_depth_u8(raw: np.ndarray) -> np.ndarray:
    """Map metric/compressed Depth to inverse-depth uint8 deterministically."""
    if raw.ndim == 3:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
        millimetres = gray * DEPTH_COMPRESSED_SCALE
    elif raw.ndim == 2:
        millimetres = raw.astype(np.float32)
    else:
        raise RuntimeError(f"Unsupported Depth shape: {raw.shape}")
    valid = (millimetres >= DEPTH_MM_MIN) & (millimetres <= DEPTH_MM_MAX)
    with np.errstate(divide="ignore"):
        inverse = 1.0 / np.where(valid, millimetres, 1.0)
    normalised = (inverse - 1.0 / DEPTH_MM_MAX) / (
        1.0 / DEPTH_MM_MIN - 1.0 / DEPTH_MM_MAX
    )
    encoded = np.where(valid, 1.0 + np.round(254.0 * np.clip(normalised, 0.0, 1.0)), 0.0)
    return encoded.astype(np.uint8)


def build_depth_u8(path: Path) -> np.ndarray:
    return encode_depth_u8(cv_imdecode(path, cv2.IMREAD_UNCHANGED))


def audit_sources() -> dict[str, Any]:
    visible = index_files(VISIBLE_ROOT, IMAGE_EXTENSIONS)
    infrared = index_files(INFRARED_ROOT, IMAGE_EXTENSIONS)
    depth = index_files(DEPTH_SOURCE_ROOT, IMAGE_EXTENSIONS)
    labels = index_files(SOURCE_LABEL_ROOT, {".txt"})
    if not (len(visible) == len(infrared) == len(depth) == len(labels) == EXPECTED_IMAGES):
        raise ValueError(
            f"Expected {EXPECTED_IMAGES} files per modality, got "
            f"visible={len(visible)}, infrared={len(infrared)}, "
            f"depth={len(depth)}, labels={len(labels)}"
        )
    if set(visible) != set(infrared) or set(visible) != set(depth) or set(visible) != set(labels):
        raise ValueError("Visible, infrared, Depth and corrected-label stem sets are not identical")

    counts = [0] * len(CLASS_NAMES)
    total = 0
    label_digest = hashlib.sha256()
    for stem in sorted(labels):
        path = labels[stem]
        payload = path.read_bytes()
        label_digest.update(stem.encode("utf-8"))
        label_digest.update(b"\0")
        label_digest.update(payload)
        label_digest.update(b"\0")
        text = payload.decode("utf-8-sig")
        for line_number, raw in enumerate(text.splitlines(), 1):
            if not raw.strip():
                continue
            fields = raw.split()
            if len(fields) != 5:
                raise ValueError(f"{path}:{line_number}: expected 5 fields, got {len(fields)}")
            try:
                class_id = int(fields[0])
                box = [float(value) for value in fields[1:]]
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: invalid numeric label") from error
            if not 0 <= class_id < len(CLASS_NAMES):
                raise ValueError(f"{path}:{line_number}: class {class_id} is outside [0,11]")
            if not all(math.isfinite(value) for value in box) or box[2] <= 0 or box[3] <= 0:
                raise ValueError(f"{path}:{line_number}: invalid xywh={box}")
            counts[class_id] += 1
            total += 1

    if total != EXPECTED_BOXES or tuple(counts) != EXPECTED_CLASS_COUNTS:
        raise RuntimeError(
            "Corrected-label fingerprint mismatch: "
            f"boxes={total}, class_counts={counts}; expected boxes={EXPECTED_BOXES}, "
            f"class_counts={list(EXPECTED_CLASS_COUNTS)}"
        )
    return {
        "visible": visible,
        "infrared": infrared,
        "depth": depth,
        "labels": labels,
        "stems": sorted(visible),
        "boxes": total,
        "class_counts": counts,
        "labels_content_sha256": label_digest.hexdigest(),
    }


def source_signature(inventory: dict[str, Any]) -> str:
    digest = hashlib.sha256(DATA_SCHEMA.encode("utf-8"))
    for stem in inventory["stems"]:
        for key in ("visible", "infrared", "depth", "labels"):
            path = inventory[key][stem]
            stat = path.stat()
            digest.update(f"{key}|{stem}|{path.name}|{stat.st_size}|{stat.st_mtime_ns}\n".encode("utf-8"))
    return digest.hexdigest()


def estimate_prepared_bytes(inventory: dict[str, Any], sample_count: int = 64) -> dict[str, int]:
    stems = inventory["stems"]
    indices = np.linspace(0, len(stems) - 1, min(sample_count, len(stems)), dtype=int)
    sizes: list[int] = []
    for index in indices:
        stem = stems[int(index)]
        image = build_bgri(inventory["visible"][stem], inventory["infrared"][stem])
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError(f"PNG size probe failed for {stem}")
        sizes.append(int(encoded.nbytes))
    estimated = int(np.mean(sizes) * len(stems))
    free = shutil.disk_usage(PROJECT_ROOT.parent).free
    reserve = 8 * 1024**3
    if not PREPARED_IMAGE_ROOT.exists() and estimated + reserve > free:
        raise RuntimeError(
            f"Insufficient disk for lossless four-channel PNG: estimated={estimated / 1024**3:.2f} GiB, "
            f"free={free / 1024**3:.2f} GiB, required reserve={reserve / 1024**3:.1f} GiB"
        )
    return {"sample_count": len(sizes), "estimated_png_bytes": estimated, "free_bytes": free, "reserve_bytes": reserve}


def write_data_yaml() -> None:
    payload = {
        "path": str(PREPARED_ROOT),
        "train": "images/train",
        "val": "images/train",
        "channels": 5,
        "nc": 12,
        "names": list(CLASS_NAMES),
    }
    DATA_YAML.parent.mkdir(parents=True, exist_ok=True)
    temporary = DATA_YAML.with_name(DATA_YAML.name + ".part")
    temporary.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    temporary.replace(DATA_YAML)


def prepare_depth_planes(inventory: dict[str, Any], workers: int, force: bool) -> dict[str, Any]:
    """Build the deterministic uint8 inverse-Depth cache."""
    DEPTH_PREPARED_ROOT.mkdir(parents=True, exist_ok=True)

    def prepare_one(stem: str) -> tuple[str, bool]:
        target = DEPTH_PREPARED_ROOT / f"{stem}.png"
        created = force or not target.is_file()
        if created:
            plane = build_depth_u8(inventory["depth"][stem])
            visible = cv_imdecode(inventory["visible"][stem], cv2.IMREAD_COLOR)
            if plane.shape != visible.shape[:2]:
                raise RuntimeError(
                    f"Depth plane size mismatch for {stem}: {plane.shape} vs {visible.shape[:2]}"
                )
            ok, encoded = cv2.imencode(".png", plane)
            if not ok:
                raise RuntimeError(f"Depth PNG encoding failed for {stem}")
            temporary = target.with_name(target.name + ".part")
            encoded.tofile(str(temporary))
            temporary.replace(target)
        return stem, created

    created_count = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for _, created in tqdm(
            pool.map(prepare_one, inventory["stems"]),
            total=EXPECTED_IMAGES,
            desc="Build inverse-Depth PNG",
        ):
            created_count += int(created)

    return {
        "depth_planes": EXPECTED_IMAGES,
        "created_or_replaced": created_count,
        "encoding": "inverse-depth uint8: near=255, far=1, invalid=0; "
        f"valid={DEPTH_MM_MIN:.0f}-{DEPTH_MM_MAX:.0f}mm; "
        f"compressed_mm=v*{DEPTH_COMPRESSED_SCALE:.8f}",
    }


def prepare_dataset(inventory: dict[str, Any], workers: int, force: bool) -> dict[str, Any]:
    estimate = estimate_prepared_bytes(inventory)
    PREPARED_IMAGE_ROOT.mkdir(parents=True, exist_ok=True)
    PREPARED_LABEL_ROOT.mkdir(parents=True, exist_ok=True)

    def prepare_one(stem: str) -> tuple[str, int, bool]:
        image_target = PREPARED_IMAGE_ROOT / f"{stem}.png"
        label_target = PREPARED_LABEL_ROOT / f"{stem}.txt"
        created = force or not image_target.is_file()
        if created:
            image = build_bgri(inventory["visible"][stem], inventory["infrared"][stem])
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise RuntimeError(f"Lossless PNG encoding failed for {stem}")
            temporary = image_target.with_name(image_target.name + ".part")
            encoded.tofile(str(temporary))
            temporary.replace(image_target)
        source_label = inventory["labels"][stem].read_bytes()
        if force or not label_target.is_file() or label_target.read_bytes() != source_label:
            atomic_bytes(label_target, source_label)
        return stem, image_target.stat().st_size, created

    total_bytes = 0
    created_count = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        iterator = pool.map(prepare_one, inventory["stems"])
        for _, size, created in tqdm(iterator, total=EXPECTED_IMAGES, desc="Build lossless BGRI PNG"):
            total_bytes += size
            created_count += int(created)

    depth_report = prepare_depth_planes(inventory, workers, force)
    write_data_yaml()
    verification = verify_prepared(inventory, sample_count=60)
    manifest = {
        "schema": DATA_SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_signature": source_signature(inventory),
        "images": EXPECTED_IMAGES,
        "boxes": inventory["boxes"],
        "class_counts": inventory["class_counts"],
        "labels_content_sha256": inventory["labels_content_sha256"],
        "labels_byte_copied": True,
        "channels": ["blue", "green", "red", "infrared_gray", "inverse_depth_u8"],
        "infrared_conversion": "cv2.COLOR_BGR2GRAY after cv2.IMREAD_COLOR",
        "depth_used": True,
        "depth_report": depth_report,
        "png_bytes": total_bytes,
        "png_gib": total_bytes / 1024**3,
        "created_or_replaced": created_count,
        "capacity_estimate": estimate,
        "verification": verification,
        "data_yaml": str(DATA_YAML),
    }
    atomic_json(PREPARED_ROOT / "manifest.json", manifest)
    return manifest


def verify_prepared(inventory: dict[str, Any], sample_count: int = 60) -> dict[str, Any]:
    pngs = index_files(PREPARED_IMAGE_ROOT, {".png"})
    copied_labels = index_files(PREPARED_LABEL_ROOT, {".txt"})
    depth_pngs = index_files(DEPTH_PREPARED_ROOT, {".png"})
    if (
        set(pngs) != set(inventory["stems"])
        or set(copied_labels) != set(inventory["stems"])
        or set(depth_pngs) != set(inventory["stems"])
    ):
        raise RuntimeError(
            f"Prepared stem mismatch: bgri={len(pngs)}, depth={len(depth_pngs)}, "
            f"labels={len(copied_labels)}, expected={EXPECTED_IMAGES}"
        )
    rng = np.random.default_rng(0)
    sample = sorted(rng.choice(inventory["stems"], size=min(sample_count, EXPECTED_IMAGES), replace=False).tolist())
    for stem in sample:
        prepared = cv_imdecode(pngs[stem], cv2.IMREAD_UNCHANGED)
        expected = build_bgri(inventory["visible"][stem], inventory["infrared"][stem])
        if prepared.shape != expected.shape or prepared.dtype != expected.dtype or not np.array_equal(prepared, expected):
            raise RuntimeError(f"Four-channel convention mismatch at {stem}")
        if copied_labels[stem].read_bytes() != inventory["labels"][stem].read_bytes():
            raise RuntimeError(f"Label byte-copy mismatch at {stem}")
        prepared_depth = cv_imdecode(depth_pngs[stem], cv2.IMREAD_UNCHANGED)
        expected_depth = build_depth_u8(inventory["depth"][stem])
        if not np.array_equal(prepared_depth, expected_depth):
            raise RuntimeError(f"Depth encoding mismatch at {stem}")
    return {"sampled": len(sample), "bgri_exact": True, "depth_exact": True}


def verify_reused_v15_cache(inventory: dict[str, Any]) -> dict[str, Any]:
    """Strictly validate the V15 cache without creating or rewriting any cache file."""
    manifest_path = PREPARED_ROOT / "manifest.json"
    if not manifest_path.is_file() or not V15_DATA_YAML.is_file():
        raise FileNotFoundError(f"V15 prepared cache is incomplete: {manifest_path} / {V15_DATA_YAML}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = {
        "schema": DATA_SCHEMA,
        "images": EXPECTED_IMAGES,
        "boxes": EXPECTED_BOXES,
        "labels_content_sha256": inventory["labels_content_sha256"],
    }
    mismatches = {
        key: {"expected": value, "actual": manifest.get(key)}
        for key, value in required.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"V15 cache manifest fingerprint mismatch: {mismatches}")
    data_yaml = yaml.safe_load(V15_DATA_YAML.read_text(encoding="utf-8"))
    if int(data_yaml.get("channels", 0)) != 5 or int(data_yaml.get("nc", 0)) != 12:
        raise RuntimeError(f"V15 cache data YAML mismatch: {data_yaml}")
    verification = verify_prepared(inventory, sample_count=60)
    signature_matches = manifest.get("source_signature") == source_signature(inventory)
    if not signature_matches:
        raise RuntimeError("V15 cache source signature no longer matches the 2000 source samples")
    result = {
        "mode": "read_only_reuse",
        "root": str(PREPARED_ROOT),
        "manifest": str(manifest_path),
        "manifest_schema": manifest["schema"],
        "source_signature_matches": signature_matches,
        "verification": verification,
    }
    print(f"[cache] V15 cache read-only reuse gate passed: {json.dumps(result)}")
    return result


def verify_runtime_view(inventory: dict[str, Any]) -> dict[str, Any]:
    """Verify V19's isolated labels/cache view while reusing V15 image bytes."""
    if not RUNTIME_IMAGE_ROOT.is_dir() or not RUNTIME_LABEL_ROOT.is_dir() or not DATA_YAML.is_file():
        raise FileNotFoundError(
            f"V19 runtime view is incomplete: {RUNTIME_IMAGE_ROOT} / {RUNTIME_LABEL_ROOT} / {DATA_YAML}"
        )
    runtime_images = index_files(RUNTIME_IMAGE_ROOT, {".png"})
    source_images = index_files(PREPARED_IMAGE_ROOT, {".png"})
    if set(runtime_images) != set(source_images) or set(runtime_images) != set(inventory["stems"]):
        raise RuntimeError(
            f"V19 runtime image stems mismatch: runtime={len(runtime_images)}, "
            f"source={len(source_images)}, expected={len(inventory['stems'])}"
        )
    for stem in inventory["stems"]:
        if not runtime_images[stem].samefile(source_images[stem]):
            raise RuntimeError(f"V19 runtime image is not a hard link to the verified cache at {stem}")
    runtime_labels = index_files(RUNTIME_LABEL_ROOT, {".txt"})
    if set(runtime_labels) != set(inventory["stems"]):
        raise RuntimeError(
            f"V19 runtime label stems mismatch: {len(runtime_labels)} != {len(inventory['stems'])}"
        )
    for stem in inventory["stems"]:
        if runtime_labels[stem].read_bytes() != inventory["labels"][stem].read_bytes():
            raise RuntimeError(f"V19 runtime label byte mismatch at {stem}")
    data_yaml = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    if (
        Path(data_yaml.get("path", "")).resolve() != RUNTIME_PREPARED_ROOT.resolve()
        or data_yaml.get("train") != "images/train"
        or data_yaml.get("val") != "images/train"
        or int(data_yaml.get("channels", 0)) != 5
        or int(data_yaml.get("nc", 0)) != 12
        or list(data_yaml.get("names", [])) != list(CLASS_NAMES)
    ):
        raise RuntimeError(f"V19 runtime data YAML mismatch: {data_yaml}")
    cache_path = RUNTIME_PREPARED_ROOT / "labels" / "train.cache"
    result = {
        "root": str(RUNTIME_PREPARED_ROOT),
        "image_view": str(RUNTIME_IMAGE_ROOT),
        "images_hardlinked": len(runtime_images),
        "images_same_inode": True,
        "labels_copied": len(runtime_labels),
        "labels_byte_exact": True,
        "data_yaml": str(DATA_YAML),
        "label_cache_path": str(cache_path),
        "label_cache_exists": cache_path.is_file(),
    }
    print(f"[runtime-view] V19 isolated label/cache view passed: {json.dumps(result)}")
    return result


def loader_self_test() -> dict[str, Any]:
    """Exercise the real Ultralytics path and prove all five channels survive."""
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import check_det_dataset

    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Prepared data YAML is missing: {DATA_YAML}")
    data = check_det_dataset(str(DATA_YAML))
    cfg = get_cfg()
    dataset = YOLODataset(
        img_path=data["train"],
        imgsz=1280,
        batch_size=1,
        augment=False,
        hyp=cfg,
        rect=False,
        cache=False,
        single_cls=False,
        stride=32,
        pad=0.0,
        prefix="final-check: ",
        task="detect",
        classes=None,
        data=data,
        fraction=0.001,
    )
    raw, original_shape, resized_shape = dataset.load_image(0, rect_mode=True)
    sample = dataset[0]
    formatted = sample["img"]
    if raw.ndim != 3 or raw.shape[2] != 5:
        raise RuntimeError(f"Ultralytics raw loader dropped IR/Depth: shape={raw.shape}")
    if formatted.ndim != 3 or int(formatted.shape[0]) != 5:
        raise RuntimeError(f"Ultralytics formatter dropped IR/Depth: shape={tuple(formatted.shape)}")
    result = {
        "dataset_images_in_fraction": len(dataset),
        "cv2_flag": int(dataset.cv2_flag),
        "cv2_imread_unchanged": int(cv2.IMREAD_UNCHANGED),
        "raw_hwc_shape": list(raw.shape),
        "formatted_chw_shape": list(formatted.shape),
        "original_shape": list(original_shape),
        "resized_shape": list(resized_shape),
        "channels_preserved": True,
    }
    print(f"[loader] Real YOLODataset channel gate passed: HWC={raw.shape}, CHW={tuple(formatted.shape)}")
    return result


class EQLv2BCELoss(nn.Module):
    """Elementwise EQLv2 BCE used by the documented champion run."""

    def __init__(
        self,
        num_classes: int,
        class_counts: list[int] | tuple[int, ...],
        alpha: float = 0.5,
        gamma: float = 4.0,
        mu: float = 0.5,
    ) -> None:
        super().__init__()
        counts = torch.as_tensor(class_counts, dtype=torch.float32)
        if counts.numel() != num_classes or torch.any(counts <= 0):
            raise ValueError("EQLv2 class_counts must contain one positive count per class")
        total = counts.sum()
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.mu = float(mu)
        self.class_weights = None
        # Frequency prior: g_j = n_j / (N - n_j). This produces the documented
        # initial q/r fingerprint and then update_weights maintains the ratio.
        self.register_buffer("pos_grad", counts.clone())
        self.register_buffer("neg_grad", total - counts)

    @property
    def g(self) -> torch.Tensor:
        return self.pos_grad / self.neg_grad.clamp_min(1e-10)

    @property
    def r(self) -> torch.Tensor:
        return torch.sigmoid(self.gamma * (self.g - self.mu))

    @property
    def q(self) -> torch.Tensor:
        return 1.0 + self.alpha * (1.0 - self.r)

    @staticmethod
    def distributed_sum(value: torch.Tensor) -> torch.Tensor:
        if dist.is_available() and dist.is_initialized():
            value = value.clone()
            dist.all_reduce(value, op=dist.ReduceOp.SUM)
        return value

    @torch.no_grad()
    def update_weights(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        positive_mask: torch.Tensor,
        weight: torch.Tensor,
    ) -> None:
        gradient = (logits.sigmoid() - targets).abs()
        negative_mask = ~positive_mask
        pos_update = (gradient * weight * positive_mask).sum(dim=(0, 1)).float()
        neg_update = (gradient * weight * negative_mask).sum(dim=(0, 1)).float()
        self.pos_grad.add_(self.distributed_sum(pos_update).to(self.pos_grad.device))
        self.neg_grad.add_(self.distributed_sum(neg_update).to(self.neg_grad.device))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 3 or logits.shape[-1] != self.num_classes or targets.shape != logits.shape:
            raise ValueError(f"EQLv2 expects matching (bs, anchors, {self.num_classes}) tensors")
        targets = targets.to(dtype=logits.dtype)
        positive_mask = targets > 0
        q = self.q.to(device=logits.device, dtype=logits.dtype).view(1, 1, -1)
        r = self.r.to(device=logits.device, dtype=logits.dtype).view(1, 1, -1)
        weight = torch.where(positive_mask, q, r)
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * weight
        if torch.is_grad_enabled() and logits.requires_grad:
            self.update_weights(logits.detach(), targets.detach(), positive_mask.detach(), weight.detach())
        return loss


class CriticalBandBboxLoss(BboxLoss):
    """V15 BboxLoss plus a detached, bounded multiplier on CIoU only."""

    def __init__(self, reg_max: int, alpha: float, tau: float, branch: str) -> None:
        super().__init__(reg_max)
        if not (0.0 <= alpha <= 0.15):
            raise ValueError(f"LocFocus alpha must be in [0, 0.15], got {alpha}")
        if tau <= 0.0:
            raise ValueError(f"LocFocus tau must be positive, got {tau}")
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.branch = str(branch)
        # calls, positives, q-low/mid/high, size-small/medium/large,
        # multiplier-sum, base-IoU-mass, extra-IoU-mass
        self.register_buffer("_audit", torch.zeros(12, dtype=torch.float64), persistent=False)
        self.register_buffer("_audit_max", torch.ones(1, dtype=torch.float64), persistent=False)
        self.register_buffer("_multiplier_hist", torch.zeros(151, dtype=torch.long), persistent=False)

    @staticmethod
    def input_area(target_pos: torch.Tensor, stride_pos: torch.Tensor) -> torch.Tensor:
        """Return GT area in network-input pixels from grid-space xyxy boxes."""
        wh = (target_pos[:, 2:] - target_pos[:, :2]).clamp_min(0) * stride_pos
        return wh[:, 0:1] * wh[:, 1:2]

    def multiplier(self, q: torch.Tensor, area: torch.Tensor) -> torch.Tensor:
        """Compute detached LocFocus multipliers with an exact alpha=0 identity path."""
        if self.alpha == 0.0:
            return torch.ones_like(q)
        size_factor = torch.where(
            area < LOCFOCUS_SMALL_SIDE**2,
            torch.ones_like(area),
            torch.where(
                area < LOCFOCUS_MEDIUM_SIDE**2,
                torch.full_like(area, 0.5),
                torch.zeros_like(area),
            ),
        )
        focus = torch.sigmoid((q - LOCFOCUS_LOW_IOU) / self.tau) * torch.sigmoid(
            (LOCFOCUS_HIGH_IOU - q) / self.tau
        )
        return 1.0 + self.alpha * focus * size_factor

    @torch.no_grad()
    def _update_audit(
        self,
        q: torch.Tensor,
        area: torch.Tensor,
        multiplier: torch.Tensor,
        ciou_term: torch.Tensor,
        weight: torch.Tensor,
    ) -> None:
        q_flat = q.reshape(-1)
        area_flat = area.reshape(-1)
        mult_flat = multiplier.reshape(-1)
        self._audit[0] += 1
        self._audit[1] += q_flat.numel()
        self._audit[2] += (q_flat < LOCFOCUS_LOW_IOU).sum()
        self._audit[3] += ((q_flat >= LOCFOCUS_LOW_IOU) & (q_flat <= LOCFOCUS_HIGH_IOU)).sum()
        self._audit[4] += (q_flat > LOCFOCUS_HIGH_IOU).sum()
        self._audit[5] += (area_flat < LOCFOCUS_SMALL_SIDE**2).sum()
        self._audit[6] += (
            (area_flat >= LOCFOCUS_SMALL_SIDE**2) & (area_flat < LOCFOCUS_MEDIUM_SIDE**2)
        ).sum()
        self._audit[7] += (area_flat >= LOCFOCUS_MEDIUM_SIDE**2).sum()
        self._audit[8] += mult_flat.double().sum()
        base_mass = (ciou_term.detach() * weight.detach()).double()
        self._audit[9] += base_mass.sum()
        self._audit[10] += (base_mass * (multiplier.detach().double() - 1.0)).sum()
        self._audit[11] += torch.isfinite(mult_flat).sum()
        self._audit_max.copy_(
            torch.maximum(self._audit_max, mult_flat.max().double().reshape(1))
        )
        histogram_index = ((mult_flat - 1.0) * 1000.0).round().long().clamp_(0, 150)
        self._multiplier_hist.add_(torch.bincount(histogram_index, minlength=151))

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep the original L1/DFL-free term and reweight only positive CIoU."""
        _, loss_l1 = super().forward(
            pred_dist,
            pred_bboxes,
            anchor_points,
            target_bboxes,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride,
        )
        fg_index = fg_mask.nonzero(as_tuple=True)
        if fg_index[0].numel() == 0:
            # Preserve a differentiable zero exactly as the original implementation.
            return pred_bboxes.sum() * 0.0, loss_l1

        weight = target_scores[fg_index].sum(-1, keepdim=True)
        pred_pos = pred_bboxes[fg_index]
        target_pos = target_bboxes[fg_index]
        ciou = bbox_iou(pred_pos, target_pos, xywh=False, CIoU=True).reshape(-1, 1)

        with torch.no_grad():
            q = bbox_iou(pred_pos.detach(), target_pos.detach(), xywh=False, CIoU=False).reshape(-1, 1)
            q = q.clamp(0.0, 1.0)
            stride_pos = stride.reshape(1, -1, 1).expand(fg_mask.shape[0], -1, -1)[fg_index]
            area = self.input_area(target_pos.detach(), stride_pos.detach())
            multiplier = self.multiplier(q, area)
            if not torch.isfinite(multiplier).all():
                raise RuntimeError(f"LocFocus produced NaN/Inf multipliers in {self.branch}")
            if multiplier.min() < 1.0 or multiplier.max() > 1.150001:
                raise RuntimeError(
                    f"LocFocus multiplier escaped [1, 1.150001] in {self.branch}: "
                    f"[{float(multiplier.min())}, {float(multiplier.max())}]"
                )
            self._update_audit(q, area, multiplier, 1.0 - ciou.detach(), weight)

        loss_iou = ((1.0 - ciou) * weight * multiplier).sum() / target_scores_sum
        return loss_iou, loss_l1

    def audit_report(self) -> dict[str, Any]:
        """Materialize a compact CPU audit only at epoch/checkpoint boundaries."""
        stats = self._audit.detach().cpu()
        hist = self._multiplier_hist.detach().cpu()
        positives = int(stats[1].item())

        def percentile(probability: float) -> float | None:
            if positives == 0:
                return None
            target = max(1, int(math.ceil(probability * positives)))
            index = int(torch.searchsorted(hist.cumsum(0), torch.tensor(target)).item())
            return 1.0 + min(index, 150) / 1000.0

        mean_multiplier = float(stats[8].item() / positives) if positives else None
        base_mass = float(stats[9].item())
        return {
            "branch": self.branch,
            "alpha": self.alpha,
            "tau": self.tau,
            "calls": int(stats[0].item()),
            "positive_samples": positives,
            "q_bands": {
                "lt_0p50": int(stats[2].item()),
                "0p50_to_0p85": int(stats[3].item()),
                "gt_0p85": int(stats[4].item()),
            },
            "input_size_bands": {
                "lt_32sq": int(stats[5].item()),
                "32sq_to_96sq": int(stats[6].item()),
                "ge_96sq": int(stats[7].item()),
            },
            "multiplier": {
                "mean": mean_multiplier,
                "p50_approx": percentile(0.50),
                "p90_approx": percentile(0.90),
                "p95_approx": percentile(0.95),
                "max": float(self._audit_max.item()),
            },
            "extra_iou_mass_fraction": float(stats[10].item() / base_mass) if base_mass > 0.0 else None,
            "finite_multiplier_count": int(stats[11].item()),
        }


def locfocus_equivalence_self_test() -> dict[str, Any]:
    """Prove alpha=0 loss/gradient equivalence and audit the area/multiplier rules."""
    torch.manual_seed(20261003)
    batch_size, anchors, classes = 2, 6, 3
    anchor_points = torch.tensor(
        [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [1.5, 1.5], [2.5, 2.5], [4.0, 4.0]],
        dtype=torch.float32,
    )
    stride = torch.tensor([[8.0], [8.0], [16.0], [16.0], [32.0], [32.0]], dtype=torch.float32)
    target_bboxes = torch.tensor(
        [
            [[0.5, 0.5, 2.5, 2.5], [1.0, 1.0, 4.0, 4.0], [1.0, 1.0, 5.0, 5.0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            [[0, 0, 0, 0], [0, 0, 0, 0], [1.0, 1.0, 3.0, 3.0], [0.5, 0.5, 4.5, 4.5], [1.0, 1.0, 4.0, 4.0], [0, 0, 0, 0]],
        ],
        dtype=torch.float32,
    )
    fg_mask = torch.tensor(
        [[True, True, True, False, False, False], [False, False, True, True, True, False]], dtype=torch.bool
    )
    target_scores = torch.zeros(batch_size, anchors, classes, dtype=torch.float32)
    target_scores[0, 0, 0] = 0.9
    target_scores[0, 1, 1] = 0.8
    target_scores[0, 2, 2] = 0.7
    target_scores[1, 2, 0] = 0.6
    target_scores[1, 3, 1] = 0.5
    target_scores[1, 4, 2] = 0.4
    target_scores_sum = target_scores.sum().clamp(min=1.0)
    imgsz = torch.tensor([1280.0, 1280.0])
    pred_dist_seed = torch.randn(batch_size, anchors, 4, dtype=torch.float32) * 0.1 + 1.5
    pred_bboxes_seed = target_bboxes + torch.tensor([0.12, -0.08, 0.18, 0.10])

    def run(loss_module: BboxLoss) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_dist = pred_dist_seed.clone().requires_grad_(True)
        pred_bboxes = pred_bboxes_seed.clone().requires_grad_(True)
        loss_iou, loss_l1 = loss_module(
            pred_dist,
            pred_bboxes,
            anchor_points,
            target_bboxes,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride,
        )
        grad_dist, grad_boxes = torch.autograd.grad(loss_iou + loss_l1, (pred_dist, pred_bboxes))
        return loss_iou.detach(), loss_l1.detach(), grad_dist.detach(), grad_boxes.detach()

    baseline = run(BboxLoss(reg_max=1))
    identity = run(CriticalBandBboxLoss(reg_max=1, alpha=0.0, tau=LOCFOCUS_TAU, branch="alpha0_test"))
    loss_error = max(float((baseline[0] - identity[0]).abs()), float((baseline[1] - identity[1]).abs()))
    gradient_error = max(
        float((baseline[2] - identity[2]).abs().max()),
        float((baseline[3] - identity[3]).abs().max()),
    )
    if loss_error > 1e-7 or gradient_error > 1e-6:
        raise RuntimeError(
            f"alpha=0 equivalence failed: loss_abs={loss_error:.3e}, grad_max_abs={gradient_error:.3e}"
        )

    probe = CriticalBandBboxLoss(reg_max=1, alpha=LOCFOCUS_ALPHA, tau=LOCFOCUS_TAU, branch="rule_test")
    q = torch.tensor([[0.0], [0.50], [0.675], [0.85], [1.0]])
    area = torch.tensor([[16.0**2], [31.0**2], [32.0**2], [95.0**2], [96.0**2]])
    multiplier = probe.multiplier(q, area)
    if float(multiplier.min()) < 1.0 or float(multiplier.max()) > 1.150001:
        raise RuntimeError(f"Multiplier bound test failed: {multiplier.reshape(-1).tolist()}")
    grid_boxes = torch.tensor([[0.0, 0.0, 4.0, 4.0], [0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 1.0, 1.0]])
    stride_probe = torch.tensor([[8.0], [16.0], [32.0]])
    input_area = probe.input_area(grid_boxes, stride_probe)
    if not torch.equal(input_area, torch.full_like(input_area, 32.0**2)):
        raise RuntimeError(f"Stride/area conversion failed: {input_area.reshape(-1).tolist()}")

    result = {
        "alpha0_loss_max_abs_error": loss_error,
        "alpha0_gradient_max_abs_error": gradient_error,
        "loss_tolerance": 1e-7,
        "gradient_tolerance": 1e-6,
        "multiplier_probe": multiplier.reshape(-1).tolist(),
        "stride_area_probe": input_area.reshape(-1).tolist(),
        "status": "PASS",
    }
    print(f"[LocFocus] alpha=0 equivalence and scale rules passed: {json.dumps(result)}")
    return result


class EQLv2DetectionLoss(v8DetectionLoss):
    """Keep YOLO26 assignment/regression; replace only elementwise classification BCE."""

    def __init__(self, model: torch.nn.Module, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        branch = "one2one" if tal_topk2 == 1 else "one2many"
        self.bbox_loss = CriticalBandBboxLoss(
            reg_max=self.reg_max,
            alpha=LOCFOCUS_RUNTIME_ALPHA,
            tau=LOCFOCUS_TAU,
            branch=branch,
        ).to(self.device)
        self.class_weights = None
        self.bce = EQLv2BCELoss(
            num_classes=len(CLASS_NAMES),
            class_counts=EXPECTED_CLASS_COUNTS,
            alpha=0.5,
            gamma=4.0,
            mu=0.5,
        ).to(self.device)


class SmallPosE2ELoss(E2ELoss):
    """Add a position objective only to the one-to-many P3 training logits."""

    def __init__(self, model: torch.nn.Module, loss_fn=EQLv2DetectionLoss):
        super().__init__(model, loss_fn=loss_fn)
        self.smallpos_calls = 0
        self.smallpos_selected = 0
        self.smallpos_raw_sum = 0.0

    def __call__(
        self, preds: Any, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        loss, details = super().__call__(preds, batch)
        if SMALLPOS_RUNTIME_GAIN == 0.0:
            return loss, details
        parsed = self.one2many.parse_output(preds)
        auxiliary, selected = p3_smallpos_loss(
            parsed["one2many"], batch, max_side_px=SMALLPOS_MAX_SIDE
        )
        self.smallpos_calls += 1
        self.smallpos_selected += selected
        self.smallpos_raw_sum += float(auxiliary.detach())
        weighted = SMALLPOS_RUNTIME_GAIN * auxiliary
        updated_loss = loss.clone()
        updated_loss[1] = updated_loss[1] + weighted * batch["img"].shape[0]
        updated_details = dict(details)
        updated_details["cls_loss"] = updated_details["cls_loss"] + weighted.detach()
        return updated_loss, updated_details

    def smallpos_report(self) -> dict[str, Any]:
        return {
            "calls": self.smallpos_calls,
            "selected_small_gt": self.smallpos_selected,
            "mean_raw_loss": self.smallpos_raw_sum / max(1, self.smallpos_calls),
            "gain": SMALLPOS_RUNTIME_GAIN,
            "max_side_input_px": SMALLPOS_MAX_SIDE,
            "branch": "one2many P3 only",
        }


def eqlv2_init_criterion(self: DetectionModel):
    return SmallPosE2ELoss(self, loss_fn=EQLv2DetectionLoss)


def locfocus_criterion_structure_test(model: torch.nn.Module) -> dict[str, Any]:
    """Verify that both Progressive-Loss branches received the local bbox loss."""
    criterion = eqlv2_init_criterion(model)
    branches = {
        "one2many": criterion.one2many,
        "one2one": criterion.one2one,
    }
    report: dict[str, Any] = {}
    for name, detector_loss in branches.items():
        bbox_loss = detector_loss.bbox_loss
        if not isinstance(bbox_loss, CriticalBandBboxLoss):
            raise RuntimeError(f"{name} did not receive CriticalBandBboxLoss: {type(bbox_loss)}")
        if not math.isclose(bbox_loss.alpha, LOCFOCUS_RUNTIME_ALPHA, rel_tol=0.0, abs_tol=1e-12):
            raise RuntimeError(f"{name} alpha mismatch: {bbox_loss.alpha} != {LOCFOCUS_RUNTIME_ALPHA}")
        report[name] = {
            "loss_type": type(bbox_loss).__name__,
            "alpha": bbox_loss.alpha,
            "tau": bbox_loss.tau,
            "tal_topk": int(detector_loss.assigner.topk),
            "tal_topk2": getattr(detector_loss.assigner, "topk2", None),
        }
    print(f"[LocFocus] both E2E branches passed: {json.dumps(report)}")
    return report


def eqlv2_self_test() -> dict[str, Any]:
    instance = EQLv2BCELoss(12, EXPECTED_CLASS_COUNTS, alpha=0.5, gamma=4.0, mu=0.5)
    q = instance.q.detach().cpu()
    r = instance.r.detach().cpu()
    output = instance(torch.zeros(2, 8, 12), torch.zeros(2, 8, 12))
    if not (0.99 <= float(q.min()) and float(q.max()) <= 1.500001):
        raise RuntimeError(f"EQLv2 q self-test failed: [{q.min()}, {q.max()}]")
    if not (float(r.min()) > 0 and float(r.max()) <= 1.000001):
        raise RuntimeError(f"EQLv2 r self-test failed: [{r.min()}, {r.max()}]")
    if output.shape != (2, 8, 12):
        raise RuntimeError(f"EQLv2 must return an elementwise tensor, got {tuple(output.shape)}")
    result = {
        "q_min": float(q.min()),
        "q_max": float(q.max()),
        "r_min": float(r.min()),
        "r_max": float(r.max()),
        "output_shape": list(output.shape),
    }
    print(
        "[EQLv2] weight self-test passed: "
        f"q in [{result['q_min']:.3f}, {result['q_max']:.3f}]  "
        f"r in [{result['r_min']:.3f}, {result['r_max']:.3f}]  "
        "elementwise output (2, 8, 12)"
    )
    return result


def make_5ch(yolo: YOLO, depth_init_ratio: float) -> dict[str, Any]:
    """Expand RGB pretraining to B,G,R,IR,Depth with controlled non-zero Depth."""
    old_conv = yolo.model.model[0].conv
    old_weight = old_conv.weight.detach().clone()
    if old_weight.shape[1] != 3:
        raise RuntimeError(f"Expected pretrained 3-channel stem, got {tuple(old_weight.shape)}")

    new_conv = nn.Conv2d(
        5,
        old_conv.out_channels,
        kernel_size=3,
        stride=2,
        padding=1,
        bias=old_conv.bias is not None,
        device=old_weight.device,
        dtype=old_weight.dtype,
    )
    with torch.no_grad():
        # Runtime input is B,G,R,IR while the Objects365 checkpoint expects RGB.
        new_conv.weight[:, 0].copy_(old_weight[:, 2])  # input B <- pretrained B
        new_conv.weight[:, 1].copy_(old_weight[:, 1])  # input G <- pretrained G
        new_conv.weight[:, 2].copy_(old_weight[:, 0])  # input R <- pretrained R
        new_conv.weight[:, 3].copy_(old_weight[:, 2])
        new_conv.weight[:, 3].add_(
            torch.randn_like(new_conv.weight[:, 3]) * old_weight[:, 2].std() * 0.01
        )
        # Use the mean BGRI filter direction, normalised to an exact 0.1% norm
        # ratio by default. This is non-zero from step 0 but deliberately tiny.
        reference = new_conv.weight[:, :4].float().pow(2).sum(dim=(0, 2, 3)).sqrt().mean()
        template = new_conv.weight[:, :4].mean(dim=1)
        template_norm = template.float().norm()
        if not torch.isfinite(template_norm) or float(template_norm) <= 0.0:
            raise RuntimeError("Cannot initialise Depth: mean BGRI filter norm is invalid")
        new_conv.weight[:, 4].copy_(
            template * (reference * depth_init_ratio / template_norm).to(template.dtype)
        )
        if old_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    yolo.model.model[0].conv = new_conv
    yolo.model.yaml["ch"] = 5
    expected_visible = old_weight[:, [2, 1, 0]]
    semantic_error = float((new_conv.weight[:, :3] - expected_visible).abs().max().item())
    cosine = float(
        F.cosine_similarity(
            new_conv.weight[:, 0].flatten().unsqueeze(0).float(),
            new_conv.weight[:, 3].flatten().unsqueeze(0).float(),
        ).item()
    )
    channel_norms = new_conv.weight.float().pow(2).sum(dim=(0, 2, 3)).sqrt()
    actual_depth_ratio = float((channel_norms[4] / channel_norms[:4].mean()).item())
    if semantic_error != 0.0 or cosine < 0.999 or not math.isclose(
        actual_depth_ratio, depth_init_ratio, rel_tol=1e-5, abs_tol=1e-8
    ):
        raise RuntimeError(
            f"make_5ch fingerprint failed: visible_error={semantic_error}, "
            f"input_blue_ir_cosine={cosine}, depth_ratio={actual_depth_ratio}"
        )
    print(
        "[make_5ch] First conv: RGB pretrained -> BGRI+Depth runtime; "
        f"visible_error={semantic_error:.1f}, Blue<->IR cosine={cosine:.4f}, "
        f"Depth/BGRI norm={actual_depth_ratio:.6f}"
    )
    return {
        "runtime_input_order": "B,G,R,IR,Depth",
        "visible_weight_map": "old_B,old_G,old_R",
        "infrared_init": "old_B_plus_1pct_noise",
        "depth_init": "normalised_mean_BGRI_filter",
        "depth_init_ratio": actual_depth_ratio,
        "visible_semantic_max_abs_error": semantic_error,
        "input_blue_ir_cosine": cosine,
    }


def make_multimodal_stem(yolo: YOLO, depth_init_ratio: float, fusion: str, fusion_init: str) -> dict[str, Any]:
    """分模态提取 + 显式融合：把单 Backbone 的 5 通道共享 stem 替换为 MultiModalStem。

    仅替换 model[0]（整个 stem 块），Backbone 其余 23 个模块（含全部预训练权重）零改动。
    初始化与 V19 的 make_5ch 严格等价（RGB 精确复制预训练首层、IR 复制 R 通道+1% 噪声、
    Depth 取 BGRI 均值并归一化到 0.1%），并把原 stem 的 BN 折叠进 RGB 分支，使初始化输出
    与 V19 基线逐像素一致；IR/Depth 分支从零学起，可训练特征提取路径。详见 mmstem.py。
    """
    stem_block = yolo.model.model[0]
    old_conv = stem_block.conv
    old_weight = old_conv.weight.detach().clone()
    if old_weight.shape[1] != 3:
        raise RuntimeError(f"Expected pretrained 3-channel stem, got {tuple(old_weight.shape)}")
    mm = MultiModalStem.build_from_pretrained(old_weight, depth_init_ratio, fusion, fusion_init)
    # Gate the depth init ratio against the pre-BN-fold reference used by build_from_pretrained.
    # fold_stem_bn below rescales the RGB branch, which would otherwise inflate the denominator
    # and trip this check spuriously (the depth branch itself is never touched by the fold).
    actual_ratio = mm.depth_ratio()
    if not math.isclose(actual_ratio, depth_init_ratio, rel_tol=1e-4, abs_tol=1e-8):
        raise RuntimeError(f"mmstem depth ratio {actual_ratio} != {depth_init_ratio}")
    # 原 stem 块（Conv+BN+SiLU）的 BN 折叠进 RGB 分支：初始化输出 = V19 基线可见光路径
    if hasattr(stem_block, "bn"):
        mm.fold_stem_bn(stem_block.bn)
    yolo.model.model[0] = mm
    yolo.model.yaml["ch"] = 5
    print(
        f"[make_multimodal_stem] fusion={fusion}/{fusion_init} out_ch={mm.out_ch} "
        f"depth_to_bgri_ratio={actual_ratio:.6f}"
    )
    return mm.report()


# 注：project_depth_stem 现由 mmstem.py 提供，同时兼容 MultiModalStem 与旧 5 通道 stem。


def inspect_saved_checkpoint(path: Path, max_depth_ratio: float) -> dict[str, Any]:
    """Reload a saved checkpoint and verify five channels plus non-zero bounded Depth.

    兼容 MultiModalStem（model[0] 为自定义模块，无 .conv.weight）与旧 5 通道 stem。
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved_model = checkpoint.get("ema")
    if saved_model is None:
        saved_model = checkpoint.get("model")
    if saved_model is None:
        raise RuntimeError(f"Checkpoint has neither EMA nor model: {path}")
    saved_model = getattr(saved_model, "module", saved_model)
    in_ch = stem_input_channels(saved_model)
    if in_ch != 5:
        raise RuntimeError(f"Saved checkpoint is not five-channel: first={in_ch}")
    ratio = stem_depth_ratio(saved_model)
    if not (0.0 < ratio <= max_depth_ratio + 1e-6):
        raise RuntimeError(
            f"Saved checkpoint Depth/BGRI ratio is invalid: {ratio:.8f}, cap={max_depth_ratio:.8f}"
        )
    stem = saved_model.model[0]
    report = {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "stem_type": type(stem).__name__,
        "first_conv_channels": in_ch,
        "depth_to_bgri_ratio": ratio,
        "depth_nonzero_and_bounded": True,
    }
    print(f"[checkpoint] reload gate passed: {json.dumps(report)}")
    return report


def environment_report() -> dict[str, Any]:
    import torchvision

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "ultralytics": ultralytics_version,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "pyyaml": yaml.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_build": torch.version.cuda,
    }


def validate_static_inputs(weights: Path) -> dict[str, Any]:
    if ultralytics_version != EXPECTED_ULTRALYTICS:
        raise RuntimeError(
            f"Ultralytics mismatch: expected {EXPECTED_ULTRALYTICS}, found {ultralytics_version}. "
            "V8 must use the project-local _vendor copy."
        )
    if not weights.is_file() or weights.stat().st_size < 100_000_000:
        raise FileNotFoundError(f"Missing/incomplete Objects365 checkpoint: {weights}")
    actual_sha = sha256_file(weights)
    if actual_sha != EXPECTED_WEIGHT_SHA256:
        raise RuntimeError(f"Objects365 SHA256 mismatch: expected {EXPECTED_WEIGHT_SHA256}, got {actual_sha}")
    data = {
        "weights": str(weights.resolve()),
        "weights_sha256": actual_sha,
        "environment": environment_report(),
        "environment_note": "Python/PyTorch/OpenCV/NumPy/PyYAML differ from source run by user decision; Ultralytics is pinned.",
    }
    return data


def load_and_convert_model(
    weights: Path, depth_init_ratio: float, fusion: str, fusion_init: str
) -> tuple[YOLO, dict[str, Any]]:
    torch.manual_seed(0)
    np.random.seed(0)
    DetectionModel.init_criterion = eqlv2_init_criterion
    yolo = YOLO(str(weights.resolve()))
    stem = make_multimodal_stem(yolo, depth_init_ratio, fusion, fusion_init)
    first_channels = stem_input_channels(yolo.model)
    if first_channels != 5 or int(yolo.model.yaml.get("ch", 0)) != 5:
        raise RuntimeError(f"Five-channel model gate failed: first={first_channels}, yaml.ch={yolo.model.yaml.get('ch')}")
    stem["locfocus_e2e_branches"] = locfocus_criterion_structure_test(yolo.model)
    return yolo, stem


def recipe_manifest(args: argparse.Namespace, inventory: dict[str, Any], stem: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": RECIPE_SCHEMA,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_document": "V15 full-data recipe + V18 alpha-zero equivalence + V19 small-position objective",
        "train_py": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__).resolve())},
        "intentional_differences": {
            "physical_batch": {"source": 8, "this_run": 4},
            "nbs": 64,
            "depth_fusion": {
                "v8": "absent",
                "v15": "fifth channel, non-zero init at 0.1%, hard cap at 1% of mean BGRI stem norm",
                "evidence": "V12 Depth reached about 8.4% and was confounded by low-res augmentation",
            },
            "stem_mapping": {
                "v7": "old_R,old_G,old_B,old_B+noise copied onto B,G,R,IR input",
                "v8": "old_B,old_G,old_R,old_B+noise mapped onto B,G,R,IR input",
                "reason": "Ultralytics 8.4.134 reverses BGR only for exactly three channels",
            },
            "locfocus": "disabled (alpha=0); bbox loss is V15-equivalent",
            "smallpos": "training-only center heatmap focal loss on one-to-many P3 class logits",
            "stem_architecture": {
                "v19": "single shared 5-channel stem (B,G,R,IR,Depth in one conv)",
                "v21": "MultiModalStem: three independent branches (RGB pretrained / IR / Depth) + explicit concat1x1 (or SE) fusion; original stem BN folded into RGB branch so init == V19 baseline; IR/Depth learned from scratch",
            },
        },
        "data": {
            "yaml": str(DATA_YAML),
            "runtime_root": str(RUNTIME_PREPARED_ROOT),
            "verified_v15_cache_root": str(PREPARED_ROOT),
            "images": EXPECTED_IMAGES,
            "boxes": inventory["boxes"],
            "class_counts": inventory["class_counts"],
            "labels_content_sha256": inventory["labels_content_sha256"],
            "channels": ["blue", "green", "red", "infrared_gray", "inverse_depth_u8"],
            "depth_used": True,
            "depth_encoding": "near=255, far=1, invalid=0, valid=300-19999mm",
            "validation_used": False,
        },
        "model": {
            "name": "YOLO26x",
            "init": str(args.weights.resolve()),
            "init_sha256": sha256_file(args.weights),
            "stem": stem,
            "stem_architecture": "MultiModalStem (three independent branches + explicit fusion)",
            "fusion": args.fusion,
            "fusion_init": args.fusion_init,
            "depth_init_ratio": args.depth_init_ratio,
            "depth_max_ratio": args.depth_max_ratio,
            "formal_checkpoint": "last.pt",
        },
        "eqlv2": {"alpha": 0.5, "gamma": 4.0, "mu": 0.5, "class_counts": inventory["class_counts"]},
        "locfocus": {
            "alpha": args.locfocus_alpha,
            "tau": LOCFOCUS_TAU,
            "quality": "ordinary IoU detached from autograd",
            "quality_window": [LOCFOCUS_LOW_IOU, LOCFOCUS_HIGH_IOU],
            "quality_window_form": "sigmoid((q-low)/tau) * sigmoid((high-q)/tau)",
            "area_coordinate_system": "1280 network-input pixels after letterbox",
            "size_factors": {
                "area_lt_32sq": 1.0,
                "area_32sq_to_96sq": 0.5,
                "area_ge_96sq": 0.0,
            },
            "multiplier_bounds": [1.0, 1.0 + args.locfocus_alpha],
            "target_scores_denominator": "unchanged",
            "l1_loss": "unchanged",
            "assignment": "unchanged",
            "progressive_loss": "unchanged",
            "mean_multiplier_safety_stop": LOCFOCUS_MAX_MEAN,
        },
        "smallpos": {
            "gain": args.smallpos_gain,
            "max_side_input_px": SMALLPOS_MAX_SIDE,
            "training_branch": "one2many P3",
            "positive_source": "official augmented training labels only",
            "background_policy": "ignore all GT box interiors",
            "inference_module": False,
            "one2one_assignment": "unchanged",
        },
        "training": {
            "epochs": args.epochs_override,
            "imgsz": 1280,
            "batch": 4,
            "nbs": 64,
            "optimizer": "SGD",
            "lr0": 0.01,
            "lrf": 0.01,
            "cos_lr": True,
            "momentum": 0.937,
            "weight_decay": 0.0005,
            "warmup_epochs": 3.0,
            "warmup_momentum": 0.8,
            "warmup_bias_lr": 0.1,
            "close_mosaic": 0 if args.smoke_run else 80,
            "mosaic": 1.0,
            "mixup": 0.1,
            "translate": 0.1,
            "scale": 0.5,
            "fliplr": 0.5,
            "erasing": 0.1,
            "hsv_hsv": [0.0, 0.0, 0.0],
            "seed": 0,
            "deterministic": True,
            "amp": True,
            "val": args.val_override,
            "patience": 0,
        },
        "environment": environment_report(),
        "reference_loss_fingerprint": {
            "epoch_1": {"box": 1.59447, "cls": 2.54408},
            "epoch_5": {"box": 1.41242, "cls": 1.25737},
            "epoch_25": {"box": 1.24796, "cls": 0.86140},
            "epoch_50": {"box": 1.09225, "cls": 0.66330},
            "epoch_150": {"box": 0.50969, "cls": 0.22176},
            "relative_tolerance": 0.15,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check-only", action="store_true", help="Audit sources, labels, environment and loss only.")
    action.add_argument("--prepare-only", action="store_true", help="Read-only verification of the reused V15 cache.")
    action.add_argument(
        "--final-check",
        action="store_true",
        help="Run prepared-data, real YOLODataset and five-channel structural gates without training.",
    )
    action.add_argument("--smoke-run", action="store_true", help="Run a 1-epoch, 1%%-data GPU integration test.")
    action.add_argument("--run", action="store_true", help="Start the full 150-epoch reproduction.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default=None)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prepare-workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--depth-init-ratio", type=float, default=0.001)
    parser.add_argument("--depth-max-ratio", type=float, default=0.01)
    parser.add_argument(
        "--fusion",
        default="concat1x1",
        choices=("concat1x1", "se"),
        help="显式融合方式：concat1x1=三分支拼接后 1x1 卷积；se=拼接后通道注意力(SE)+1x1 卷积",
    )
    parser.add_argument(
        "--fusion-init",
        default="identity_rgb",
        choices=("identity_rgb", "average", "random"),
        help="融合初始化：identity_rgb=初始化只放行 RGB(与 V19 基线逐像素一致)；average=三分支等权平均；random=随机",
    )
    parser.add_argument(
        "--locfocus-alpha",
        type=float,
        default=LOCFOCUS_ALPHA,
        choices=(0.0,),
        help="Pinned to zero; the V18 localization modification is disabled.",
    )
    parser.add_argument(
        "--smallpos-gain",
        type=float,
        default=SMALLPOS_GAIN,
        choices=(0.0, SMALLPOS_GAIN),
        help="Formal V19 uses 0.05; zero is reserved for a baseline smoke comparison.",
    )
    parser.add_argument("--data", type=Path, default=None, help="Override the data YAML (e.g. a train/val split view).")
    parser.add_argument("--epochs", type=int, default=None, help="Override the 150-epoch default (full-retrain-to-best-epoch).")
    parser.add_argument("--val", action="store_true", help="Enable per-epoch validation against the split val set.")
    return parser.parse_args()


def main() -> int:
    global LOCFOCUS_RUNTIME_ALPHA, SMALLPOS_RUNTIME_GAIN
    args = parse_args()
    args.data_override = Path(args.data).resolve() if args.data is not None else DATA_YAML
    args.epochs_override = int(args.epochs) if args.epochs is not None else (1 if args.smoke_run else 150)
    args.val_override = bool(args.val)
    if not any((args.check_only, args.prepare_only, args.final_check, args.smoke_run, args.run)):
        args.check_only = True
    if args.batch != 4:
        raise ValueError("V8-B4 is pinned to physical batch=4; create a separately named experiment to change it")
    if not math.isclose(args.depth_init_ratio, 0.001, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("V15 pins --depth-init-ratio to 0.001 (0.1%)")
    if not math.isclose(args.depth_max_ratio, 0.01, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("V15 pins --depth-max-ratio to 0.01 (1%)")
    if args.force_prepare:
        raise ValueError("V19 reuses the verified V15 cache read-only; --force-prepare is forbidden")
    if args.run and not math.isclose(args.locfocus_alpha, 0.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Formal V19 requires V18 LocFocus to be disabled")
    if args.run and not math.isclose(args.smallpos_gain, SMALLPOS_GAIN, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Formal V19 --run is pinned to --smallpos-gain 0.05")
    LOCFOCUS_RUNTIME_ALPHA = float(args.locfocus_alpha)
    SMALLPOS_RUNTIME_GAIN = float(args.smallpos_gain)

    static = validate_static_inputs(args.weights)
    eql = eqlv2_self_test()
    locfocus_self_test = locfocus_equivalence_self_test()
    smallpos_check = smallpos_self_test()
    inventory = audit_sources()
    audit = {
        **static,
        "source_images": len(inventory["stems"]),
        "source_boxes": inventory["boxes"],
        "class_counts": inventory["class_counts"],
        "labels_content_sha256": inventory["labels_content_sha256"],
        "eqlv2_self_test": eql,
        "locfocus_self_test": locfocus_self_test,
        "locfocus_runtime_alpha": LOCFOCUS_RUNTIME_ALPHA,
        "smallpos_self_test": smallpos_check,
        "smallpos_runtime_gain": SMALLPOS_RUNTIME_GAIN,
    }
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if args.check_only:
        return 0

    if args.final_check:
        prepared_verification = verify_reused_v15_cache(inventory)
        runtime_view_verification = verify_runtime_view(inventory)
        loader_verification = loader_self_test()
        yolo, stem = load_and_convert_model(args.weights, args.depth_init_ratio, args.fusion, args.fusion_init)
        cap_verification = project_depth_stem(yolo.model, args.depth_max_ratio)
        model_verification = {
            "stem": stem,
            "stem_type": type(yolo.model.model[0]).__name__,
            "input_channels": stem_input_channels(yolo.model),
            "yaml_ch": int(yolo.model.yaml.get("ch", 0)),
        }
        model_verification["depth_cap"] = cap_verification
        if model_verification["input_channels"] != 5 or model_verification["yaml_ch"] != 5:
            raise RuntimeError(f"Final five-channel model gate failed: {model_verification}")
        print(
            json.dumps(
                {
                    "final_check": "PASS",
                    "prepared": prepared_verification,
                    "runtime_view": runtime_view_verification,
                    "loader": loader_verification,
                    "model": model_verification,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    manifest = verify_reused_v15_cache(inventory)
    runtime_view = verify_runtime_view(inventory)
    print(
        json.dumps(
            {"prepared_cache": manifest, "runtime_view": runtime_view},
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.prepare_only:
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Data are ready, but GPU training will not be started on CPU.")
    if torch.cuda.get_device_properties(0).total_memory < 20 * 1024**3:
        raise RuntimeError("V8-B4 at 1280 requires a GPU with at least 20 GiB VRAM")

    yolo, stem = load_and_convert_model(args.weights, args.depth_init_ratio, args.fusion, args.fusion_init)
    # Stash the already-built MultiModalStem (model.0) so the patched get_model can
    # inject it into the freshly rebuilt nc=12 / ch=5 model.  We also clear the
    # checkpoint (yolo.ckpt = None) so YOLO.train() skips its "reload from
    # self.model.yaml" branch; the Trainer's setup_model then rebuilds the model from
    # the original weights ``.pt`` with the data's class count (12) and channels (5),
    # remaps the cls head from the Obj365-pretrained weights, and our get_model patch
    # swaps the plain 5-ch Conv stem for the MultiModalStem.
    global MMSTEM_CONVERTED_STEM, MMSTEM_ORIGINAL_CKPT, MMSTEM_ORIGINAL_YAML
    MMSTEM_CONVERTED_STEM = yolo.model.model[0]
    # Capture the already-loaded pretrained checkpoint (dict) and the model yaml (dict)
    # so the patched get_model can rebuild the head for the data's nc (12) / channels
    # (5) and transfer the backbone.  Fall back to torch.load if YOLO did not expose
    # the checkpoint as a dict.
    _ckpt_src = yolo.ckpt
    if not isinstance(_ckpt_src, dict):
        _ckpt_src = torch.load(str(args.weights), map_location="cpu")
    MMSTEM_ORIGINAL_CKPT = _ckpt_src
    # Prefer the plain-dict yaml stored in the checkpoint; fall back to the model's yaml
    # (coerced to a dict) so DetectionModel(cfg=..., ...) sees a real dict.
    _yaml = MMSTEM_ORIGINAL_CKPT.get("yaml") or MMSTEM_ORIGINAL_CKPT.get("model_yaml")
    if not isinstance(_yaml, dict):
        _yaml = dict(yolo.model.yaml)
    MMSTEM_ORIGINAL_YAML = _yaml
    yolo.ckpt = None
    recipe = recipe_manifest(args, inventory, stem)
    run_name = args.name or (
        f"smoke_v21_mmstem_{args.fusion}_smallpos_g{int(args.smallpos_gain * 1000):03d}_b4"
        if args.smoke_run
        else f"v21_mmstem_{args.fusion}_smallpos_p3_g005_b4_seed0"
    )

    depth_audit: dict[str, Any] = {
        "calls": 0,
        "max_allowed_ratio": args.depth_max_ratio,
        "max_observed_before_ratio": 0.0,
        "current_model_ratio": None,
        "current_ema_ratio": None,
    }

    def locfocus_reports(trainer, require_initialized: bool = False) -> dict[str, Any]:
        model = getattr(trainer.model, "module", trainer.model)
        criterion = getattr(model, "criterion", None)
        if criterion is None:
            if require_initialized:
                raise RuntimeError("Actual training criterion was not initialized after an epoch")
            return {}
        reports: dict[str, Any] = {}
        for branch_name in ("one2many", "one2one"):
            detector_loss = getattr(criterion, branch_name, None)
            bbox_loss = getattr(detector_loss, "bbox_loss", None)
            if not isinstance(bbox_loss, CriticalBandBboxLoss):
                raise RuntimeError(
                    f"Actual {branch_name} criterion lost CriticalBandBboxLoss: {type(bbox_loss)}"
                )
            reports[branch_name] = bbox_loss.audit_report()
        return reports

    def smallpos_report(trainer, require_initialized: bool = False) -> dict[str, Any]:
        model = getattr(trainer.model, "module", trainer.model)
        criterion = getattr(model, "criterion", None)
        if criterion is None:
            if require_initialized:
                raise RuntimeError("Small-position criterion was not initialized")
            return {}
        if not isinstance(criterion, SmallPosE2ELoss):
            raise RuntimeError(f"Unexpected training criterion: {type(criterion)}")
        return criterion.smallpos_report()

    def constrain_depth(trainer) -> None:
        model_stats = project_depth_stem(trainer.model, args.depth_max_ratio)
        depth_audit["calls"] += 1
        depth_audit["max_observed_before_ratio"] = max(
            float(depth_audit["max_observed_before_ratio"]), model_stats["ratio_before"]
        )
        depth_audit["current_model_ratio"] = model_stats["ratio_after"]
        ema_holder = getattr(trainer, "ema", None)
        ema_model = getattr(ema_holder, "ema", None)
        if ema_model is not None:
            ema_stats = project_depth_stem(ema_model, args.depth_max_ratio)
            depth_audit["max_observed_before_ratio"] = max(
                float(depth_audit["max_observed_before_ratio"]), ema_stats["ratio_before"]
            )
            depth_audit["current_ema_ratio"] = ema_stats["ratio_after"]

    def save_recipe(trainer) -> None:
        payload = dict(recipe)
        payload["save_dir"] = str(trainer.save_dir)
        payload["depth_cap_runtime"] = dict(depth_audit)
        payload["locfocus_runtime"] = locfocus_reports(trainer)
        payload["smallpos_runtime"] = smallpos_report(trainer)
        atomic_json(Path(trainer.save_dir) / "recipe_manifest.json", payload)

    def audit_locfocus_epoch(trainer) -> None:
        reports = locfocus_reports(trainer, require_initialized=True)
        for branch_name, report in reports.items():
            mean_multiplier = report["multiplier"]["mean"]
            print(f"[LocFocus][epoch={int(trainer.epoch) + 1}][{branch_name}] {json.dumps(report)}")
            if mean_multiplier is not None and mean_multiplier > LOCFOCUS_MAX_MEAN:
                raise RuntimeError(
                    f"LocFocus mean multiplier {mean_multiplier:.6f} exceeded the safety stop "
                    f"{LOCFOCUS_MAX_MEAN:.6f} in {branch_name}"
                )
        position_report = smallpos_report(trainer, require_initialized=True)
        print(f"[SmallPos][epoch={int(trainer.epoch) + 1}] {json.dumps(position_report)}")
        save_recipe(trainer)

    def gate_train_end(trainer) -> None:
        report = smallpos_report(trainer, require_initialized=True)
        if args.smallpos_gain > 0.0 and report["selected_small_gt"] <= 0:
            raise RuntimeError("Small-position supervision never saw a qualifying training box")
        save_recipe(trainer)

    def gate_train_start(trainer) -> None:
        first = stem_input_channels(trainer.model)
        yaml_channels = int(trainer.model.yaml.get("ch", trainer.data.get("channels", 0)))
        if first != 5 or yaml_channels != 5 or int(trainer.data.get("channels", 0)) != 5:
            raise RuntimeError(
                f"Five-channel start gate failed: first={first}, yaml={yaml_channels}, data={trainer.data.get('channels')}"
            )
        constrain_depth(trainer)
        if float(depth_audit["current_model_ratio"]) <= 0.0:
            raise RuntimeError("Depth is zero at train start; must be genuinely three-modal")
        print(
            "[gate] Five-channel model/data gate passed; "
            f"Depth/BGRI={float(depth_audit['current_model_ratio']):.6f}"
        )
        save_recipe(trainer)

    yolo.add_callback("on_train_start", gate_train_start)
    yolo.add_callback("on_train_batch_end", constrain_depth)
    yolo.add_callback("on_train_epoch_end", audit_locfocus_epoch)
    yolo.add_callback("on_train_end", constrain_depth)
    yolo.add_callback("on_train_end", gate_train_end)
    # 关键修复：load_and_convert_model 已把第一层替换为 MultiModalStem（键变为 rgb_conv /
    # ir_conv / depth_conv，不再是 model.0.conv）。若让 Ultralytics 用原始 3ch 权重路径重载，
    # The MultiModalStem is injected by the patched DetectionTrainer.get_model (which
    # rebuilds the model with the data's nc/channels and remaps the cls head, then swaps
    # the plain 5-ch stem for our MultiModalStem).  We therefore do NOT pass ``model``
    # here -- ``yolo.model`` already points at the original weights ``.pt`` path so
    # Ultralytics rebuilds correctly.
    kwargs = {
        "model": str(args.weights),
        "data": str(args.data_override),
        "epochs": args.epochs_override,
        "imgsz": 1280,
        "batch": 4,
        "nbs": 64,
        "device": args.device,
        "workers": min(args.workers, 2) if args.smoke_run else args.workers,
        "project": str(args.project),
        "name": run_name,
        "exist_ok": False,
        "optimizer": "SGD",
        "lr0": 0.01,
        "lrf": 0.01,
        "cos_lr": True,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        "cls_pw": 0.0,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.0,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "bgr": 0.0,
        "mosaic": 1.0,
        "mixup": 0.1,
        "cutmix": 0.0,
        "copy_paste": 0.0,
        "erasing": 0.1,
        "close_mosaic": 0 if args.smoke_run else 80,
        "seed": 0,
        "deterministic": True,
        "amp": True,
        "patience": 0,
        "val": args.val_override,
        "plots": False,
        "save": True,
        "save_period": -1,
        "cache": False,
        "rect": False,
        "multi_scale": 0.0,
        "fraction": 0.01 if args.smoke_run else 1.0,
        "max_det": 100,
        "iou": 0.65,
        "compile": False,
        "pretrained": True,
        "cls_remap": False,
        "verbose": True,
    }
    yolo.train(**kwargs)
    trainer = yolo.trainer
    if not Path(trainer.last).is_file():
        raise RuntimeError(f"Training ended without last.pt: {trainer.last}")
    checkpoint_report = inspect_saved_checkpoint(Path(trainer.last), args.depth_max_ratio)
    final_recipe = dict(recipe)
    final_recipe["save_dir"] = str(trainer.save_dir)
    final_recipe["depth_cap_runtime"] = dict(depth_audit)
    final_recipe["locfocus_runtime"] = locfocus_reports(trainer, require_initialized=True)
    final_recipe["smallpos_runtime"] = smallpos_report(trainer, require_initialized=True)
    final_recipe["checkpoint_reload"] = checkpoint_report
    atomic_json(Path(trainer.save_dir) / "recipe_manifest.json", final_recipe)
    print(f"Training complete: {trainer.save_dir}")
    print(f"FORMAL CHECKPOINT (document protocol): {trainer.last}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
