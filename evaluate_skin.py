"""Exploratory evaluation of box-prompted SAM ViT-B on skin lesions (PH2 dermoscopy dataset).

# WHY SAM WORKS ON SKIN:
# SAM was trained on SA-1B: about 11M ordinary (natural) photographs - not medical scans.
# Dermoscopy images are RGB photographs of the skin surface, so they are much closer to
# SAM's training images than CT slices are, and SAM processes them natively without any
# domain adaptation (no HU windowing, no grey-to-RGB copying).
# Box-prompted SAM on skin lesions has been reported as a zero-shot baseline in the
# literature (e.g. Mattjie et al. 2023; Hu et al. 2023) - VERIFY these citations before
# putting them in the report.
# This demonstrates cross-domain generalisation beyond CT imaging.

Usage
-----
    python -B evaluate_skin.py --data_dir data/PH2Dataset/ --save_viz
    python -B evaluate_skin.py --data_dir data/PH2Dataset/ --dry_run     # no SAM, writes nothing

Expected layout (PH2):
    PH2Dataset/PH2 Dataset images/IMD002/IMD002_Dermoscopic_Image/IMD002.bmp   (RGB input)
    PH2Dataset/PH2 Dataset images/IMD002/IMD002_lesion/IMD002_lesion.bmp       (mask, 255 = lesion)

Protocol (same idea as the spleen Baseline)
-------------------------------------------
PH2 has one image per patient and no slices, so there is no 80/20 volume split. Instead
every image is a query once (leave-one-image-out, like the spleen v3 held-out study):
  * support_box (default): the support is the OTHER image whose 64x64 grey thumbnail is
    most similar (cosine, as run_evaluation.py); its lesion box, rescaled to the query
    image size, is the SAM box prompt. The query's own mask is never used for prompting.
  * gt_box (oracle upper bound): the query's own ground-truth box. Not comparable with
    the spleen results; report it separately.
Images are given to SAM at their native resolution (SAM resizes internally).
Metrics, SAM call, multimask selection and timing are identical to evaluate_organ.py.
Summary = mean ± std (ddof 0) over images.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.dont_write_bytecode = True

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from evaluate_organ import (  # noqa: E402
    CHECKPOINT_NAME,
    TABLE_KEYS,
    Extremes,
    bbox,
    load_engine,
    resolve_checkpoint,
    resolve_output_dir,
    run_box,
    save_grid,
    save_triptych,
    summarise_rows,
    summary_line,
    thumb,
    write_outputs,
)
from src import DEFAULT_SEED  # noqa: E402
from src.metrics import METRIC_KEYS  # noqa: E402
from src.preprocessing import load_image_rgb  # noqa: E402


DATASET_LABEL = {"ph2": "PH2", "kaggle_ph2": "PH2", "isic2018": "ISIC"}
DEFAULT_OUT = {"ph2": "skin", "kaggle_ph2": "skin", "isic2018": "skin_isic"}
MASK_THRESHOLD = 127  # masks are 0/255; JPEG-compressed masks (Kaggle copy) have grey edge artefacts


def _pair_by_stem(images: list[Path], masks: list[Path], mask_suffix: str) -> list[tuple[str, Path, Path]]:
    """Match image <ID>.<ext> to mask <ID><mask_suffix>.<ext>; report unmatched files."""
    mask_by_id = {}
    for m in masks:
        if m.stem.endswith(mask_suffix):
            mask_by_id.setdefault(m.stem[: -len(mask_suffix)], m)
    img_by_id = {}
    for i in images:
        img_by_id.setdefault(i.stem, i)
    ids = sorted(set(img_by_id) & set(mask_by_id))
    lone_i, lone_m = sorted(set(img_by_id) - set(mask_by_id)), sorted(set(mask_by_id) - set(img_by_id))
    if lone_i or lone_m:
        print(f"warning: {len(lone_i)} images without mask {lone_i[:5]}, {len(lone_m)} masks without image {lone_m[:5]}")
    return [(k, img_by_id[k], mask_by_id[k]) for k in ids]


def find_kaggle_ph2(data_dir: Path) -> list[tuple[str, Path, Path]]:
    """Kaggle 'ISIC2018 + PH2' archive: <split>/images/images/IMDxxx.jpg + <split>/masks/masks/IMDxxx_lesion.jpg.

    NOTE: in this copy every image and mask was resized to 384 x 384 (original PH2 is 768 x 560, so the
    aspect ratio is changed) and the masks were saved as lossy JPEG. Results are therefore not directly
    comparable with papers that use the original PH2 files; say so when reporting them.
    """
    images = sorted(p for p in data_dir.rglob("IMD*.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
                    and not p.stem.endswith("_lesion") and "mask" not in p.parent.name.lower())
    masks = sorted(p for p in data_dir.rglob("IMD*_lesion.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    if not images:
        raise SystemExit(f"No IMD* images found under {data_dir}.")
    return _pair_by_stem(images, masks, "_lesion")


def find_isic(data_dir: Path) -> list[tuple[str, Path, Path]]:
    """ISIC images ISIC_<id>.jpg|png with masks ISIC_<id>_segmentation.png|jpg anywhere under data_dir
    (official ISIC 2018 Task 1 folders and the Kaggle copy both match)."""
    exts = (".jpg", ".jpeg", ".png")
    images = sorted(p for p in data_dir.rglob("ISIC_*.*") if p.suffix.lower() in exts
                    and "_segmentation" not in p.stem and "_superpixels" not in p.stem)
    masks = sorted(p for p in data_dir.rglob("ISIC_*_segmentation.*") if p.suffix.lower() in exts)
    if not images:
        raise SystemExit(f"No ISIC_* images found under {data_dir}.")
    return _pair_by_stem(images, masks, "_segmentation")


def load_mask(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"cannot read mask {path}")
    return (m > MASK_THRESHOLD).astype(np.uint8)


def find_ph2(data_dir: Path) -> list[tuple[str, Path, Path]]:
    """Return sorted (image_id, image_path, mask_path) for every PH2 case with both files."""
    roots = [data_dir / "PH2 Dataset images", data_dir]
    root = next((r for r in roots if r.is_dir() and any(r.glob("IMD*"))), None)
    if root is None:
        raise SystemExit(f"No IMD* case folders found under {data_dir} (expected 'PH2 Dataset images/IMDxxx/').")
    cases, missing = [], []
    for d in sorted(p for p in root.glob("IMD*") if p.is_dir()):
        img = d / f"{d.name}_Dermoscopic_Image" / f"{d.name}.bmp"
        msk = d / f"{d.name}_lesion" / f"{d.name}_lesion.bmp"
        (cases if img.is_file() and msk.is_file() else missing).append((d.name, img, msk))
    if missing:
        print(f"warning: {len(missing)} case folders without image or lesion mask skipped: "
              f"{[m[0] for m in missing][:10]}")
    return cases


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data/PH2Dataset/")
    ap.add_argument("--dataset", choices=("ph2", "kaggle_ph2", "isic2018"), default="ph2",
                    help="ph2 = original PH2 folders (BMP); kaggle_ph2 = PH2 part of the Kaggle ISIC2018+PH2 "
                         "archive (384x384 JPG); isic2018 = ISIC_<id> images + ISIC_<id>_segmentation masks")
    ap.add_argument("--checkpoint", default=CHECKPOINT_NAME)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--prompt", choices=("support_box", "gt_box"), default="support_box")
    ap.add_argument("--max_images", type=int, default=None, help="use only the first N images (quick runs)")
    ap.add_argument("--device", default="auto", help="cpu | cuda | auto")
    ap.add_argument("--output_dir", default=None, help="default: results/exploratory/skin/")
    ap.add_argument("--save_viz", action="store_true")
    ap.add_argument("--n_viz", type=int, default=10)
    ap.add_argument("--dry_run", action="store_true", help="discover/pair only; no SAM, writes nothing")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    out_dir = resolve_output_dir(a.output_dir, DEFAULT_OUT[a.dataset])
    tag = DATASET_LABEL[a.dataset]
    data_dir = Path(a.data_dir)
    if not data_dir.is_absolute():
        data_dir = (PROJECT_ROOT / data_dir) if (PROJECT_ROOT / data_dir).exists() else data_dir.resolve()
    cases = {"ph2": find_ph2, "kaggle_ph2": find_kaggle_ph2, "isic2018": find_isic}[a.dataset](data_dir)
    if a.max_images:
        cases = cases[: a.max_images]
    if len(cases) < 2:
        raise SystemExit("Need at least two PH2 images.")

    # pass 1: thumbnails and lesion boxes (normalised to [0, 1] so they transfer across image sizes)
    info, skipped = [], []
    for cid, ip, mp in cases:
        img, m = load_image_rgb(ip), load_mask(mp)
        if img.shape[:2] != m.shape:
            skipped.append({"image": cid, "reason": f"shape mismatch {img.shape[:2]} vs {m.shape}"})
            continue
        if int(m.sum()) == 0:
            skipped.append({"image": cid, "reason": "empty lesion mask"})
            continue
        h, w = m.shape
        info.append({"id": cid, "img": ip, "mask": mp, "hw": (h, w), "px": int(m.sum()),
                     "box_n": bbox(m) / np.array([w - 1, h - 1, w - 1, h - 1], np.float32),
                     "thumb": thumb(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))})
    bank = np.stack([d["thumb"] for d in info])
    partner = []
    for k, d in enumerate(info):
        sim = bank @ d["thumb"]
        sim[k] = -np.inf  # leave-one-image-out
        partner.append(info[int(np.argmax(sim))])
    sizes = sorted({d["hw"] for d in info})
    print(f"{tag}: {len(info)} images ({len(skipped)} skipped) | dataset {a.dataset} | sizes {sizes[:4]} "
          f"| prompt {a.prompt} | seed {a.seed}", flush=True)
    for s in skipped[:5]:
        print(f"  skipped {s['image']}: {s['reason']}")
    if a.dry_run:
        for d, s in list(zip(info, partner))[:3]:
            print(f"  e.g. query {d['id']} {d['hw']} <- support {s['id']}")
        print("dry run: nothing written, SAM not loaded")
        return 0

    engine = load_engine(resolve_checkpoint(a.checkpoint), a.device, a.seed)
    rng = np.random.default_rng(a.seed)
    viz_idx = set(rng.choice(len(info), min(a.n_viz, len(info)), replace=False).tolist()) if a.save_viz else set()
    viz_dir = out_dir / "viz"
    ext = Extremes(5)
    rows = []
    hdr = f"{'Image':<10}{'Dice':>8}{'IoU':>8}{'Precision':>10}{'Recall':>8}{'BIoU':>8}{'Time(ms)':>10}"
    print(hdr + "\n" + "-" * len(hdr), flush=True)
    t_start = time.time()
    for k, (d, s) in enumerate(zip(info, partner)):
        row = {"image": d["id"], "support_image": s["id"], "prompt": a.prompt, "gt_px": d["px"],
               "status": "failed", "error": ""}
        try:
            img, gt = load_image_rgb(d["img"]), load_mask(d["mask"]) > 0
            h, w = d["hw"]
            src = s if a.prompt == "support_box" else d
            box = np.round(src["box_n"] * np.array([w - 1, h - 1, w - 1, h - 1], np.float32))
            r = run_box(engine, img, box, gt)
            for key in (*METRIC_KEYS, "inference_ms"):
                if not math.isfinite(float(r[key])):
                    raise ValueError(f"non-finite {key}")
                row[key] = float(r[key])
            row.update(status="success", box_xyxy=[float(v) for v in box], sam_score=float(r["sam_score"]),
                       pred_px=int(r["mask"].sum()))
            ext.add({"dice": row["dice"], "image": img, "gt": gt, "pred": r["mask"], "box": box, "label": d["id"]})
            if k in viz_idx:
                save_triptych(viz_dir / f"{d['id']}_dice{row['dice']:.2f}.png", img, gt, r["mask"], box,
                              f"Skin lesion ({tag}) | {d['id']} | Dice {row['dice']:.3f} | prompt {a.prompt}",
                              "Dermoscopy image (RGB)")
            print(f"{d['id']:<10}" + "".join(f"{row[key]:>{wd}.3f}" for key, wd in zip(TABLE_KEYS, (8, 8, 10, 8, 8)))
                  + f"{row['inference_ms']:>10.0f}", flush=True)
        except Exception as e:  # noqa: BLE001 - recorded, never silently dropped
            row["error"] = f"{type(e).__name__}: {e}"
            print(f"{d['id']:<10}  FAILED {row['error']}", flush=True)
        rows.append(row)

    summ, per_img = summarise_rows(rows, "image")
    if a.save_viz and ext.best:
        save_grid(viz_dir / "grid.png", ext.best, ext.worst, f"Best 5 (top) and Worst 5 (bottom) — Skin Lesion ({tag})")
    fields = ["image", "support_image", "prompt", "status", "error", *METRIC_KEYS, "inference_ms", "sam_score",
              "gt_px", "pred_px", "box_xyxy"]
    meta = {
        "organ": DEFAULT_OUT[a.dataset], "dataset": a.dataset, "modality": "Dermoscopy (RGB)",
        "data_note": ("Kaggle copy: images and masks resized to 384x384, masks JPEG (thresholded at 127)"
                      if a.dataset == "kaggle_ph2" else ""),
        "data_dir": str(data_dir), "checkpoint": CHECKPOINT_NAME,
        "device": str(engine.device), "seed": a.seed,
        "protocol": {"prompt": a.prompt, "pairing": "leave-one-image-out nearest 64x64 grey thumbnail (cosine)"
                     if a.prompt == "support_box" else "n/a", "resolution": "native",
                     "aggregation": "mean over images; std over images (ddof 0)"},
        "images_total": len(cases), "skipped": skipped, "runtime_s": round(time.time() - t_start, 1),
        "summary": summ,
    }
    write_outputs(out_dir, rows, fields, meta)
    print("-" * len(hdr))
    print(summary_line("SKIN" if tag == "PH2" else "SKIN-ISIC", summ) + f"  ({summ['n_success']}/{summ['n_rows']} images ok)")
    print(f"saved: {out_dir / 'metrics.json'}" + (f" | viz: {viz_dir}" if a.save_viz else ""))
    return 0 if summ["n_success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
