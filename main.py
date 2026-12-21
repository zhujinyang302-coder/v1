#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V19 inference using the unchanged V15 scale-aware submission protocol.

Every image keeps the validated global original+hflip protocol at 1280.  For
high-resolution images only, two overlapping full-height crops are also run at
1280, giving small targets about 1.6x more pixels on the feature maps.  Crop
ownership is split at the image centre to suppress boundary duplicates, then
same-class global/tile detections are confidence-weighted at IoU>=0.55 before
the final class-aware NMS and Top-100.  Low-resolution images never use tiles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any


# === 适配本项目（原 /root/autodl-tmp/... 服务器路径改为本项目布局） ===
# 脚本所在目录即 V19 工程根（推理产物 runs/infer 落在此处）。
PROJECT_ROOT = Path(__file__).resolve().parent
# 半决赛测试集：本项目 input/test/AIC2026_PHASE_2_1000 下 visible/infrared/depth 各 1000。
# 若使用决赛集 PHASE_3_1000，请用 --test-root 覆盖。
DEFAULT_TEST_ROOT = Path(os.environ.get("V21_TEST_ROOT", r"d:/算法精英大赛——面向城市场景的多模态目标检测/input/test/AIC2026_PHASE_2_1000"))
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs" / "infer"
EXPECTED_ULTRALYTICS = "8.4.134"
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
ZIP_TIMESTAMP = (2026, 1, 1, 0, 0, 0)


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
from tqdm import tqdm
from ultralytics import YOLO, __version__ as ultralytics_version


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


def index_images(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing image directory: {folder}")
    result: dict[str, Path] = {}
    for path in folder.iterdir():
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.stem in result:
            raise ValueError(f"Duplicate stem in {folder}: {path.stem}")
        result[path.stem] = path.resolve()
    return result


def cv_imdecode(path: Path, flag: int) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, flag) if encoded.size else None
    if image is None:
        raise ValueError(f"OpenCV failed to decode {path}")
    return image


DEPTH_MM_MIN = 300.0
DEPTH_MM_MAX = 19999.0
DEPTH_COMPRESSED_SCALE = 20000.0 / 255.0  # <=255 tier: mm = v * 20000/255


def encode_depth_u8(raw: np.ndarray) -> np.ndarray:
    """Unified inverse-depth uint8 plane: near=255, far=1, invalid=0.

    Must stay byte-identical in behaviour to the training-side encoder in
    train.py -- train/inference consistency is a documented silent-failure
    point of this project.
    """
    if raw.ndim == 3:
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mm = gray * DEPTH_COMPRESSED_SCALE
    elif raw.ndim == 2:
        mm = raw.astype(np.float32)
    else:
        raise RuntimeError(f"Unsupported depth ndim: {raw.shape}")
    valid = (mm >= DEPTH_MM_MIN) & (mm <= DEPTH_MM_MAX)
    with np.errstate(divide="ignore"):
        inv = 1.0 / np.where(valid, mm, 1.0)
    norm = (inv - 1.0 / DEPTH_MM_MAX) / (1.0 / DEPTH_MM_MIN - 1.0 / DEPTH_MM_MAX)
    out = np.where(valid, 1.0 + np.round(254.0 * np.clip(norm, 0.0, 1.0)), 0.0)
    return out.astype(np.uint8)


def read_bgri_depth(visible_path: Path, infrared_path: Path, depth_path: Path) -> np.ndarray:
    bgr = cv_imdecode(visible_path, cv2.IMREAD_COLOR)
    ir3 = cv_imdecode(infrared_path, cv2.IMREAD_COLOR)
    if bgr.shape[:2] != ir3.shape[:2]:
        raise ValueError(f"BGR/IR spatial mismatch for {visible_path.stem}")
    ir_gray = cv2.cvtColor(ir3, cv2.COLOR_BGR2GRAY)
    bgri = np.concatenate((bgr, ir_gray[..., None]), axis=2)
    depth_raw = cv_imdecode(depth_path, cv2.IMREAD_UNCHANGED)
    depth = encode_depth_u8(depth_raw)
    if bgri.dtype != np.uint8 or bgri.shape[2] != 4:
        raise RuntimeError(f"Invalid BGRI tensor for {visible_path.stem}: {bgri.shape}, {bgri.dtype}")
    if depth.shape != bgri.shape[:2]:
        raise RuntimeError(f"Depth plane size mismatch for {visible_path.stem}: {depth.shape} vs {bgri.shape[:2]}")
    frame = np.concatenate((bgri, depth[..., None]), axis=2)
    return np.ascontiguousarray(frame)


def letterbox_bgri(image: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    height, width = image.shape[:2]
    gain = min(size / height, size / width)
    resized_width = int(round(width * gain))
    resized_height = int(round(height * gain))
    if (resized_width, resized_height) != (width, height):
        bgri = cv2.resize(
            image[:, :, :4], (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
        )
        depth = cv2.resize(
            image[:, :, 4], (resized_width, resized_height), interpolation=cv2.INTER_NEAREST
        )
        image = np.concatenate((bgri, depth[:, :, None]), axis=2)
    pad_width = size - resized_width
    pad_height = size - resized_height
    left = int(round(pad_width / 2 - 0.1))
    right = int(round(pad_width / 2 + 0.1))
    top = int(round(pad_height / 2 - 0.1))
    bottom = int(round(pad_height / 2 + 0.1))
    frame = cv2.copyMakeBorder(
        image[:, :, :4], top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114, 114)
    )
    depth_pad = cv2.copyMakeBorder(
        image[:, :, 4], top, bottom, left, right, cv2.BORDER_CONSTANT, value=0
    )
    output = np.concatenate((frame, depth_pad[:, :, None]), axis=2)
    if output.shape != (size, size, 5):
        raise RuntimeError(f"Letterbox produced {output.shape}, expected {(size, size, 5)}")
    return np.ascontiguousarray(output), gain, (float(left), float(top))


def box_iou(one: np.ndarray, many: np.ndarray) -> np.ndarray:
    if many.size == 0:
        return np.empty((0,), dtype=np.float32)
    intersection_wh = np.maximum(0.0, np.minimum(one[2:], many[:, 2:]) - np.maximum(one[:2], many[:, :2]))
    intersection = intersection_wh[:, 0] * intersection_wh[:, 1]
    one_area = max(0.0, float(one[2] - one[0])) * max(0.0, float(one[3] - one[1]))
    many_area = np.maximum(0.0, many[:, 2] - many[:, 0]) * np.maximum(0.0, many[:, 3] - many[:, 1])
    return intersection / np.maximum(one_area + many_area - intersection, 1e-12)


def extract_rows(result: Any) -> list[dict[str, Any]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.detach().float().cpu().numpy()
    scores = boxes.conf.detach().float().cpu().numpy()
    classes = boxes.cls.detach().long().cpu().numpy()
    rows: list[dict[str, Any]] = []
    for box, score, class_id in zip(xyxy, scores, classes):
        cid = int(class_id)
        if not 0 <= cid < len(CLASS_NAMES):
            raise ValueError(f"Model emitted invalid class {cid}")
        rows.append({"class_id": cid, "score": float(score), "box": box.astype(np.float32)})
    return rows


def deletterbox(rows: list[dict[str, Any]], gain: float, pad: tuple[float, float], width: int, height: int) -> None:
    pad_x, pad_y = pad
    for row in rows:
        box = np.asarray(row["box"], dtype=np.float32)
        box[[0, 2]] = (box[[0, 2]] - pad_x) / gain
        box[[1, 3]] = (box[[1, 3]] - pad_y) / gain
        box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
        row["box"] = box


def merge_tta_mean(
    original: list[dict[str, Any]], flipped: list[dict[str, Any]], match_iou: float
) -> list[dict[str, Any]]:
    """Greedy one-to-one same-class pairing used by the documented mean TTA."""
    fused: list[dict[str, Any]] = []
    for class_id in range(len(CLASS_NAMES)):
        left = [row for row in original if row["class_id"] == class_id]
        right = [row for row in flipped if row["class_id"] == class_id]
        candidates: list[tuple[float, float, int, int]] = []
        if left and right:
            right_boxes = np.asarray([row["box"] for row in right], dtype=np.float32)
            for left_index, row in enumerate(left):
                overlaps = box_iou(np.asarray(row["box"], dtype=np.float32), right_boxes)
                for right_index in np.flatnonzero(overlaps >= match_iou):
                    candidates.append(
                        (
                            float(overlaps[right_index]),
                            float(row["score"] + right[int(right_index)]["score"]),
                            left_index,
                            int(right_index),
                        )
                    )
        candidates.sort(reverse=True)
        used_left: set[int] = set()
        used_right: set[int] = set()
        for _, _, left_index, right_index in candidates:
            if left_index in used_left or right_index in used_right:
                continue
            used_left.add(left_index)
            used_right.add(right_index)
            left_score = max(float(left[left_index]["score"]), 1e-9)
            right_score = max(float(right[right_index]["score"]), 1e-9)
            fused_box = (
                np.asarray(left[left_index]["box"], dtype=np.float32) * left_score
                + np.asarray(right[right_index]["box"], dtype=np.float32) * right_score
            ) / (left_score + right_score)
            fused.append(
                {
                    "class_id": class_id,
                    "score": 0.5 * (left_score + right_score),
                    "box": fused_box,
                    "tta_support": 2,
                }
            )
        fused.extend({**row, "tta_support": 1} for index, row in enumerate(left) if index not in used_left)
        fused.extend({**row, "tta_support": 1} for index, row in enumerate(right) if index not in used_right)
    return sorted(fused, key=lambda row: row["score"], reverse=True)


def class_aware_nms(rows: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for class_id in range(len(CLASS_NAMES)):
        candidates = sorted(
            (row for row in rows if row["class_id"] == class_id),
            key=lambda row: row["score"],
            reverse=True,
        )
        while candidates:
            best = candidates.pop(0)
            kept.append(best)
            if candidates:
                boxes = np.asarray([row["box"] for row in candidates], dtype=np.float32)
                overlaps = box_iou(np.asarray(best["box"], dtype=np.float32), boxes)
                candidates = [row for row, overlap in zip(candidates, overlaps) if float(overlap) < threshold]
    return sorted(kept, key=lambda row: row["score"], reverse=True)


def encode_row(row: dict[str, Any], width: int, height: int) -> bytes | None:
    class_id = int(row["class_id"])
    score = float(row["score"])
    box = np.asarray(row["box"], dtype=np.float64)
    if box.shape != (4,) or not np.isfinite(box).all() or not math.isfinite(score):
        return None
    x1 = float(np.clip(box[0], 0, width - 1))
    y1 = float(np.clip(box[1], 0, height - 1))
    x2 = float(np.clip(box[2], 0, width))
    y2 = float(np.clip(box[3], 0, height))
    if x2 <= x1 or y2 <= y1:
        return None
    values = (
        (x1 + x2) / (2.0 * width),
        (y1 + y2) / (2.0 * height),
        (x2 - x1) / width,
        (y2 - y1) / height,
        float(np.clip(score, 0, 1)),
    )
    if values[2] <= 0 or values[3] <= 0:
        return None
    return (f"{class_id} " + " ".join(f"{value:.8f}" for value in values) + "\n").encode("ascii")


def deterministic_zip(source_dir: Path, target: Path, stems: list[str]) -> None:
    temporary = target.with_name(target.name + ".part")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for stem in stems:
            path = source_dir / f"{stem}.txt"
            info = zipfile.ZipInfo(f"{stem}.txt", date_time=ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes())
    temporary.replace(target)


def validate_checkpoint(yolo: YOLO, weights: Path) -> dict[str, Any]:
    from mmstem import stem_input_channels, stem_depth_ratio

    model = yolo.model
    first_channels = stem_input_channels(model)
    yaml_channels = int(model.yaml.get("ch", model.yaml.get("channels", 0)))
    if first_channels != 5 or yaml_channels != 5:
        raise RuntimeError(f"Checkpoint is not five-channel: first={first_channels}, yaml={yaml_channels}")
    depth_ratio = stem_depth_ratio(model)
    if not 0.0 < depth_ratio <= 0.010001:
        raise RuntimeError(
            f"Depth/BGRI norm ratio must be non-zero and <=1%, got {depth_ratio:.8f}"
        )
    names = yolo.names
    ordered = tuple(str(names[i]) for i in range(len(names))) if isinstance(names, dict) else tuple(names)
    if ordered != CLASS_NAMES:
        raise RuntimeError(f"Checkpoint class order mismatch: expected={CLASS_NAMES}, actual={ordered}")
    stem = model.model[0]
    return {
        "path": str(weights.resolve()),
        "sha256": sha256_file(weights),
        "bytes": weights.stat().st_size,
        "stem_type": type(stem).__name__,
        "first_conv_channels": first_channels,
        "yaml_channels": yaml_channels,
        "depth_to_bgri_norm_ratio": depth_ratio,
        "depth_ratio_gate": "0 < ratio <= 0.010001",
    }


def predict_tensor_batch(yolo: YOLO, batch: np.ndarray, args: argparse.Namespace) -> list[Any]:
    """Run a pre-letterboxed NHWC uint8 batch without any implicit channel swap."""
    tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    return yolo.predict(
        source=tensor,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.pre_max_det,
        nms=True,
        agnostic_nms=False,
        augment=False,
        device=args.device,
        verbose=False,
        save=False,
        stream=False,
        half=getattr(args, "half", False),
    )


def predict_single_view(yolo: YOLO, image: np.ndarray, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Predict one BGRI view and return boxes in that view's native coordinates."""
    height, width = image.shape[:2]
    letterboxed, gain, pad = letterbox_bgri(image, args.imgsz)
    results = predict_tensor_batch(yolo, letterboxed[None, ...], args)
    rows = extract_rows(results[0])
    deletterbox(rows, gain, pad, width, height)
    return rows


def merge_scale_weighted(
    global_rows: list[dict[str, Any]], tile_rows: list[dict[str, Any]], match_iou: float
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Greedily pair global/tile boxes and fuse coordinates without lowering scores."""
    fused: list[dict[str, Any]] = []
    paired = 0
    unmatched_global = 0
    unmatched_tile = 0
    for class_id in range(len(CLASS_NAMES)):
        left = [row for row in global_rows if row["class_id"] == class_id]
        right = [row for row in tile_rows if row["class_id"] == class_id]
        candidates: list[tuple[float, float, int, int]] = []
        if left and right:
            right_boxes = np.asarray([row["box"] for row in right], dtype=np.float32)
            for left_index, row in enumerate(left):
                overlaps = box_iou(np.asarray(row["box"], dtype=np.float32), right_boxes)
                for right_index in np.flatnonzero(overlaps >= match_iou):
                    candidates.append(
                        (
                            float(overlaps[right_index]),
                            float(row["score"] + right[int(right_index)]["score"]),
                            left_index,
                            int(right_index),
                        )
                    )
        candidates.sort(reverse=True)
        used_left: set[int] = set()
        used_right: set[int] = set()
        for _, _, left_index, right_index in candidates:
            if left_index in used_left or right_index in used_right:
                continue
            used_left.add(left_index)
            used_right.add(right_index)
            global_score = max(float(left[left_index]["score"]), 1e-9)
            tile_score = max(float(right[right_index]["score"]), 1e-9)
            fused_box = (
                np.asarray(left[left_index]["box"], dtype=np.float32) * global_score
                + np.asarray(right[right_index]["box"], dtype=np.float32) * tile_score
            ) / (global_score + tile_score)
            fused.append(
                {
                    "class_id": class_id,
                    # Multi-scale NMS convention: keep the stronger calibrated score.
                    "score": max(global_score, tile_score),
                    "box": fused_box,
                    "tta_support": int(left[left_index].get("tta_support", 1)),
                    "scale_support": 2,
                }
            )
            paired += 1
        for index, row in enumerate(left):
            if index not in used_left:
                fused.append({**row, "scale_support": 1})
                unmatched_global += 1
        for index, row in enumerate(right):
            if index not in used_right:
                fused.append({**row, "scale_support": 1})
                unmatched_tile += 1
    diagnostics = {
        "scale_paired": paired,
        "scale_unmatched_global": unmatched_global,
        "scale_unmatched_tile": unmatched_tile,
    }
    return sorted(fused, key=lambda row: row["score"], reverse=True), diagnostics


def predict_scale_aware(
    yolo: YOLO, bgri: np.ndarray, args: argparse.Namespace
) -> tuple[list[dict[str, Any]], tuple[int, int], dict[str, int]]:
    height, width = bgri.shape[:2]

    # Preserve V7's global original+hflip path exactly.
    letterboxed, gain, pad = letterbox_bgri(bgri, args.imgsz)
    flipped_view = np.ascontiguousarray(letterboxed[:, ::-1])
    # Inference sequentially (batch=1) to cap peak GPU memory on small GPUs;
    # mathematically identical to the original batched path (each view is
    # forwarded independently, so fused coordinates/scores are unchanged).
    results0 = predict_tensor_batch(yolo, letterboxed[None, ...], args)
    results1 = predict_tensor_batch(yolo, flipped_view[None, ...], args)
    original = extract_rows(results0[0])
    flipped = extract_rows(results1[0])
    for row in flipped:
        box = np.asarray(row["box"], dtype=np.float32)
        row["box"] = np.asarray(
            [args.imgsz - box[2], box[1], args.imgsz - box[0], box[3]], dtype=np.float32
        )
    deletterbox(original, gain, pad, width, height)
    deletterbox(flipped, gain, pad, width, height)
    global_fused = merge_tta_mean(original, flipped, args.match_iou)
    global_rows = class_aware_nms(global_fused, args.iou)

    tile_rows: list[dict[str, Any]] = []
    tile_raw = 0
    tile_views = 0
    use_tiles = (
        not args.disable_tiles
        and width >= args.highres_min_width
        and height >= args.highres_min_height
        and width > args.tile_width
    )
    if use_tiles:
        tile_width = min(args.tile_width, width)
        split_x = width / 2.0
        starts = (0, width - tile_width)
        for tile_index, x0 in enumerate(starts):
            crop = np.ascontiguousarray(bgri[:, x0 : x0 + tile_width])
            predicted = predict_single_view(yolo, crop, args)
            tile_views += 1
            tile_raw += len(predicted)
            for row in predicted:
                box = np.asarray(row["box"], dtype=np.float32)
                box[[0, 2]] += float(x0)
                centre_x = float((box[0] + box[2]) * 0.5)
                owns_centre = centre_x <= split_x if tile_index == 0 else centre_x > split_x
                if owns_centre:
                    tile_rows.append(
                        {
                            **row,
                            "box": box,
                            "tile_source": "left" if tile_index == 0 else "right",
                        }
                    )

    scale_fused, scale_diagnostics = merge_scale_weighted(
        global_rows, tile_rows, args.scale_match_iou
    )
    final_rows = class_aware_nms(scale_fused, args.iou)
    selected = final_rows[: args.top]
    diagnostics = {
        "original": len(original),
        "flipped": len(flipped),
        "tta_paired": sum(int(row.get("tta_support", 1) == 2) for row in global_fused),
        "tta_unpaired": sum(int(row.get("tta_support", 1) == 1) for row in global_fused),
        "global_after_nms": len(global_rows),
        "highres_images": int(use_tiles),
        "lowres_images": int(not use_tiles),
        "tile_views": tile_views,
        "tile_raw": tile_raw,
        "tile_owned": len(tile_rows),
        **scale_diagnostics,
        "after_final_nms": len(final_rows),
        "selected": len(selected),
    }
    return selected, (width, height), diagnostics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Use the full-run last.pt")
    parser.add_argument("--test-root", type=Path, default=DEFAULT_TEST_ROOT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.65)
    parser.add_argument("--iou", type=float, default=0.65)
    parser.add_argument("--match-iou", type=float, default=0.55)
    parser.add_argument("--scale-match-iou", type=float, default=0.55)
    parser.add_argument("--tile-width", type=int, default=1200)
    parser.add_argument("--highres-min-width", type=int, default=1600)
    parser.add_argument("--highres-min-height", type=int, default=900)
    parser.add_argument(
        "--disable-tiles",
        action="store_true",
        help="Diagnostic A/B only; formal V19 submission keeps high-resolution tiles enabled.",
    )
    parser.add_argument("--pre-max-det", type=int, default=1000)
    parser.add_argument("--top", type=int, default=100)
    parser.add_argument("--expected-images", type=int, default=1000)
    parser.add_argument("--limit", type=int, default=0, help="Smoke subset; no zip is created when nonzero.")
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if ultralytics_version != EXPECTED_ULTRALYTICS:
        raise RuntimeError(f"Expected Ultralytics {EXPECTED_ULTRALYTICS}, got {ultralytics_version}")
    if (args.imgsz, args.conf, args.iou, args.match_iou, args.scale_match_iou, args.top) != (
        1280,
        0.65,
        0.65,
        0.55,
        0.55,
        100,
    ):
        raise ValueError(
            "V19 formal protocol is pinned to the V8 settings: imgsz=1280, conf=.65, iou=.65, "
            "TTA/scale match IoU=.55 and top=100"
        )
    if (args.tile_width, args.highres_min_width, args.highres_min_height) != (1200, 1600, 900):
        raise ValueError("V19 formal tile geometry is pinned to width=1200 and high-res gate=1600x900")
    if args.disable_tiles and args.limit == 0:
        raise ValueError("--disable-tiles is smoke-test only; a formal V19 package must keep tiles enabled")
    if not args.weights.is_file() or args.weights.stat().st_size < 100_000_000:
        raise FileNotFoundError(f"Missing/incomplete last.pt: {args.weights}")
    if args.weights.name != "last.pt":
        raise ValueError("The V19 full-data protocol requires last.pt, not best.pt")

    visible = index_images(args.test_root / "visible")
    infrared = index_images(args.test_root / "infrared")
    depth = index_images(args.test_root / "depth")
    if set(visible) != set(infrared) or set(visible) != set(depth):
        raise RuntimeError("Test visible/infrared/depth stem sets differ")
    stems = sorted(visible)
    if len(stems) != args.expected_images:
        raise RuntimeError(f"Expected {args.expected_images} test pairs, found {len(stems)}")
    if args.limit:
        if not 1 <= args.limit <= len(stems):
            raise ValueError("--limit must be in [1, number of test images]")
        stems = stems[: args.limit]

    yolo = YOLO(str(args.weights.resolve()))
    checkpoint = validate_checkpoint(yolo, args.weights)
    if args.check_only:
        print(json.dumps({"checkpoint": checkpoint, "test_pairs": len(stems)}, ensure_ascii=False, indent=2))
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; GPU inference is required")

    output = (
        args.output
        or DEFAULT_OUTPUT_ROOT / time.strftime("v19_smallpos_p3_g005_c065_%Y%m%d_%H%M%S")
    ).resolve()
    output.mkdir(parents=True, exist_ok=False)
    txt_dir = output / "txt"
    txt_dir.mkdir()

    diagnostics = Counter()
    total_boxes = 0
    empty_images = 0
    images_at_cap = 0
    for stem in tqdm(stems, desc="YOLO26x V19 BGRI+Depth inference"):
        bgri = read_bgri_depth(visible[stem], infrared[stem], depth[stem])
        rows, (width, height), image_diagnostics = predict_scale_aware(yolo, bgri, args)
        diagnostics.update(image_diagnostics)
        encoded = [line for row in rows if (line := encode_row(row, width, height)) is not None]
        payload = b"".join(encoded)
        if len(payload.splitlines()) > args.top:
            raise RuntimeError(f"{stem}: output exceeds Top-{args.top}")
        atomic_bytes(txt_dir / f"{stem}.txt", payload)
        count = len(payload.splitlines())
        total_boxes += count
        empty_images += int(count == 0)
        images_at_cap += int(count == args.top)

    manifest: dict[str, Any] = {
        "schema": "aic2026-yolo26-v19-smallpos-scale-aware-inference",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checkpoint": checkpoint,
        "ultralytics": ultralytics_version,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(torch.cuda.current_device()),
        "test_images": len(stems),
        "channels": ["blue", "green", "red", "infrared_gray", "inverse_depth_u8"],
        "depth_used": "5th channel; non-zero 0.1% init and <=1% trained stem cap; inverse-depth u8",
        "calibration": False,
        "model_ensemble": False,
        "protocol": {
            "imgsz": 1280,
            "conf": 0.65,
            "per_view_class_nms_iou": 0.65,
            "hflip_tta": True,
            "same_class_pair_iou": 0.55,
            "paired_box": "confidence_weighted_mean",
            "paired_score": "arithmetic_mean",
            "unmatched_boxes": "retained",
            "high_resolution_gate": {"min_width": 1600, "min_height": 900},
            "high_resolution_views": ["global", "global_hflip", "left_1200", "right_1200"],
            "low_resolution_views": ["global", "global_hflip"],
            "tile_width": 1200,
            "tile_ownership": "box centre split at image centre",
            "global_tile_match_iou": 0.55,
            "global_tile_box": "confidence_weighted_mean",
            "global_tile_score": "maximum",
            "final_class_nms_iou": 0.65,
            "global_top": 100,
        },
        "counts": {
            "boxes": total_boxes,
            "empty_images": empty_images,
            "images_at_top100": images_at_cap,
        },
        "diagnostics": dict(diagnostics),
    }
    if args.limit == 0:
        files = list(txt_dir.glob("*.txt"))
        if len(files) != args.expected_images:
            raise RuntimeError(f"Submission requires {args.expected_images} TXT files, found {len(files)}")
        zip_path = output / "submission_v19_smallpos_p3_g005_tiles_c0.65.zip"
        deterministic_zip(txt_dir, zip_path, stems)
        manifest["package"] = {
            "path": str(zip_path),
            "sha256": sha256_file(zip_path),
            "bytes": zip_path.stat().st_size,
        }
    else:
        manifest["package"] = None
        manifest["note"] = "Subset smoke run; zip intentionally not created."
    atomic_json(output / "inference_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
