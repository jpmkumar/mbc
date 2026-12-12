#!/usr/bin/env python3
"""Paper E, Week 1 Day 4-5: frozen, label-blind DINOv2 features (protocol §4).

Reads a cohort manifest CSV with columns
    image_id, image_path, mask_path   (mask_path may be empty when no mask exists)
and writes, for each input regime,
    results/features/<cohort>_<regime>_dinov2_vitl14.pt
containing only {"image_ids": [...], "features": FloatTensor[N, 1024], "meta": {...}}.
Labels are deliberately NOT read or stored here.

Regimes
  whole : full frame, converted to RGB, letter-boxed (zero padding) to a square,
          resized to 224x224. No mask is used.
  roi   : bounding box of all non-zero mask pixels (union over the image's masks,
          ';'-separated paths allowed), expanded by a 10% margin on each side,
          clipped to the image, then letter-boxed to 224x224.

Encoder: DINOv2 ViT-L/14 (torch.hub facebookresearch/dinov2, 'dinov2_vitl14'),
eval mode, no gradients, CLS embedding (1024-d). Weights are never updated.

Usage (from repo root, on the GPU server):
  .venv/bin/python papers/paper_e/scripts/extract_dinov2.py \
      --manifest papers/paper_e/data/manifests/busbra.csv --cohort busbra \
      --regimes whole roi --out-dir papers/paper_e/results/features
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
ROI_MARGIN = 0.10
SIZE = 224


def letterbox(img: Image.Image, size: int = SIZE) -> Image.Image:
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas.resize((size, size), Image.BICUBIC)


def mask_bbox(mask_paths: list[str], shape_wh: tuple[int, int]) -> tuple[int, int, int, int] | None:
    union = None
    for mp in mask_paths:
        m = np.asarray(Image.open(mp).convert("RGB")).max(axis=2) > 0
        if m.shape[::-1] != shape_wh:  # mask stored at a different size
            m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(shape_wh, Image.NEAREST)) > 0
        union = m if union is None else (union | m)
    if union is None or not union.any():
        return None
    ys, xs = np.where(union)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    mx, my = int(round((x1 - x0) * ROI_MARGIN)), int(round((y1 - y0) * ROI_MARGIN))
    w, h = shape_wh
    return max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)


def load_input(row: dict, regime: str) -> tuple[torch.Tensor, str]:
    img = Image.open(row["image_path"]).convert("RGB")
    note = ""
    if regime == "roi":
        masks = [p for p in (row.get("mask_path") or "").split(";") if p]
        box = mask_bbox(masks, img.size) if masks else None
        if box is None:
            note = "no_mask_or_empty_mask"
        else:
            img = img.crop(box)
    x = torch.from_numpy(np.asarray(letterbox(img), dtype=np.float32) / 255.0).permute(2, 0, 1)
    return (x - IMAGENET_MEAN) / IMAGENET_STD, note


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--regimes", nargs="+", default=["whole", "roi"], choices=["whole", "roi"])
    ap.add_argument("--out-dir", default="papers/paper_e/results/features")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    with open(args.manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    for required in ("image_id", "image_path"):
        if required not in rows[0]:
            raise SystemExit(f"manifest lacks column {required!r}")
    if len({r['image_id'] for r in rows}) != len(rows):
        raise SystemExit("duplicate image_id in manifest")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # full fp32 and deterministic kernels so a re-run reproduces the same features
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    hub_dir = Path(torch.hub.get_dir())
    ckpts = sorted((hub_dir / "checkpoints").glob("dinov2_vitl14*.pth"))
    weights_sha = {c.name: sha256(c) for c in ckpts}
    code_dirs = sorted(hub_dir.glob("facebookresearch_dinov2_*"))
    code_sha = {}
    for cd in code_dirs:
        h = hashlib.sha256()
        for f in sorted(cd.rglob("*.py")):
            h.update(f.relative_to(cd).as_posix().encode()); h.update(f.read_bytes())
        code_sha[cd.name] = h.hexdigest()
    print(json.dumps({"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                      "weights_sha256": weights_sha, "hub_code_sha256": code_sha}), flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for regime in args.regimes:
        t0 = time.time()
        feats, notes = [], {}
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            xs = []
            for r in batch:
                x, note = load_input(r, regime)
                xs.append(x)
                if note:
                    notes[r["image_id"]] = note
            with torch.no_grad():
                z = model(torch.stack(xs).to(device))
            feats.append(z.float().cpu())
        features = torch.cat(feats)
        path = out_dir / f"{args.cohort}_{regime}_dinov2_vitl14.pt"
        torch.save({
            "image_ids": [r["image_id"] for r in rows],
            "features": features,
            "meta": {
                "cohort": args.cohort, "regime": regime, "encoder": "dinov2_vitl14 (torch.hub, frozen, CLS)",
                "input_size": SIZE, "roi_margin": ROI_MARGIN if regime == "roi" else None,
                "n": len(rows), "dim": int(features.shape[1]), "notes": notes,
                "manifest": str(args.manifest), "manifest_sha256": sha256(Path(args.manifest)),
                "torch": torch.__version__, "seconds": round(time.time() - t0, 1),
                "precision": "fp32 (no autocast, TF32 off)", "weights_sha256": weights_sha,
                "hub_code_sha256": code_sha,
            },
        }, path)
        digest = sha256(path)
        (out_dir / f"{path.stem}.sha256").write_text(f"{digest}  {path.name}\n")
        print(json.dumps({"file": str(path), "n": len(rows), "dim": int(features.shape[1]),
                          "roi_fallbacks": len(notes), "sha256": digest}))


if __name__ == "__main__":
    main()
