#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a 90/10 train/val split view from the verified cache for epoch selection.

The runtime loader appends Depth by stem from the global DEPTH_PREPARED_ROOT, so
the val view only needs hard-linked BGRI PNGs + byte-exact labels; no separate
depth directory is required.  This keeps prepared_view (all 2000) intact for the
final full-data retrain.

Usage: python make_split_view.py
Produces: <project>/prepared_view_a/{images/{train,val}, labels/{train,val}, full_data.yaml}
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

import train


def main() -> int:
    inventory = train.audit_sources()
    stems = sorted(inventory["stems"])
    n = len(stems)
    k = int(0.9 * n)
    train_stems = stems[:k]
    val_stems = stems[k:]
    print(f"[split] {n} stems -> train={len(train_stems)} val={len(val_stems)}")

    view = train.PROJECT_ROOT / "prepared_view_a"
    for split, sl in (("train", train_stems), ("val", val_stems)):
        img_dir = view / "images" / split
        lbl_dir = view / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for stem in sl:
            src_img = train.PREPARED_IMAGE_ROOT / f"{stem}.png"
            dst_img = img_dir / f"{stem}.png"
            if not dst_img.exists():
                os.link(src_img, dst_img)  # hard link -> no extra disk cost
            src_lbl = train.PREPARED_LABEL_ROOT / f"{stem}.txt"
            dst_lbl = lbl_dir / f"{stem}.txt"
            if not dst_lbl.exists() or dst_lbl.read_bytes() != src_lbl.read_bytes():
                dst_lbl.write_bytes(src_lbl.read_bytes())
        print(f"[split] {split}: {len(sl)} images+labels linked")

    payload = {
        "path": str(view),
        "train": "images/train",
        "val": "images/val",
        "channels": 5,
        "nc": 12,
        "names": list(train.CLASS_NAMES),
    }
    yaml_path = view / "full_data.yaml"
    temporary = yaml_path.with_name(yaml_path.name + ".part")
    temporary.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    temporary.replace(yaml_path)
    print(f"[split] wrote {yaml_path}")
    print("SPLIT_VIEW_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
