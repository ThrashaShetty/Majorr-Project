"""Exploratory multi-organ evaluation of box-prompted SAM ViT-B on MSD-format CT datasets.

This is an EXPLORATORY extension. It does not modify or re-use any output of the finalized
spleen pipeline; it imports the spleen pipeline's functions read-only so that the logic is
identical, and writes only under results/exploratory/<organ>/.

Usage
-----
    python -B evaluate_organ.py --organ liver --data_dir data/Task03_Liver/ --save_viz
    python -B evaluate_organ.py --organ pancreas --data_dir data/Task07_Pancreas/ --save_viz
    python -B evaluate_organ.py --organ lung_tumour --data_dir data/Task06_Lung/ --save_viz

    # check the slice extraction / split / pairing without loading SAM (writes nothing):
    python -B evaluate_organ.py --organ liver --data_dir data/Task03_Liver/ --dry_run

Organ label reference
---------------------
    Task03 Liver    --label_idx 1   (label 2 = liver tumour, skipped by default;
                                     use --label_idx 1,2 for the whole liver incl. tumour)
    Task06 Lung     --label_idx 1   (NOTE: label 1 is the lung TUMOUR, not the lung organ)
    Task07 Pancreas --label_idx 1   (label 2 = pancreas tumour, skipped by default;
                                     use --label_idx 1,2 for the whole pancreas incl. tumour)

Protocol (mirrors the spleen pipeline exactly)
----------------------------------------------
Slices (src/preprocessing.py):
  * every 5th axial slice along array axis 2 (z = 0, 5, 10, ...)
  * rot90 orientation, HU clipped to [-200, 300] and scaled to uint8, resized to 512 x 512
    (image bilinear, mask nearest)
  * a slice is excluded if image/label shapes differ, image std < 1 grey level (low_contrast),
    or fewer than 50 foreground pixels after resizing (no_foreground)
Split: case (patient) level, 80 % support / 20 % query, numpy default_rng(seed) permutation
  (src.preprocessing.split_cases) - no patient appears on both sides.
Prompt (--prompt):
  * support_box (default, = spleen "Baseline"): each query slice is paired with the support
    slice whose 64x64 thumbnail is most similar (cosine, as run_evaluation.py "nearest");
    the support mask's tight bounding box is used unchanged as the SAM box prompt.
    The query's own ground truth is never used for prompting.
  * gt_box (oracle upper bound): the query's own ground-truth box. NOT comparable with
    the spleen results; report it separately and say it uses the answer to build the prompt.
Inference (src/baseline.py): SAM ViT-B, multimask_output=True, highest predicted-IoU mask.
Metrics (src/metrics.py): Dice, IoU, Precision, Recall, Boundary IoU (2 % band),
  inference_ms = image encoding + prompt decoding.
Aggregation: per-slice rows -> per-volume means -> summary = mean (± std, ddof 0) over
  volumes (the spleen results are also per-patient means). Slice-level means are also saved.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.dont_write_bytecode = True
try:  # never crash on a non-UTF-8 Windows console because of ± or —
    sys.stdout.reconfigure(errors="replace")
except AttributeError:
    pass

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src import DEFAULT_SEED  # noqa: E402
from src.metrics import METRIC_KEYS  # noqa: E402
from src.preprocessing import (  # noqa: E402
    FOREGROUND_VALUE,
    HU_MAX,
    HU_MIN,
    MIN_FG_PIXELS,
    MIN_IMAGE_STD,
    SLICE_STEP,
    SUPPORT_FRACTION,
    find_case_pairs,
    normalize_ct,
    orient_slice,
    resize_image,
    resize_mask,
    split_cases,
)

EXPLORATORY_DIR = PROJECT_ROOT / "results" / "exploratory"
CHECKPOINT_NAME = "sam_vit_b_01ec64.pth"
DPI = 150
GT_RGB = (0, 255, 0)      # green
PRED_RGB = (255, 0, 0)    # red
BOX_COLOR = "#ffd400"     # yellow
TABLE_KEYS = ("dice", "iou", "precision", "recall", "boundary_iou")


# --------------------------------------------------------------------------- #
# Shared helpers (also imported by evaluate_skin.py)
# --------------------------------------------------------------------------- #
def resolve_checkpoint(path: str | Path) -> Path:
    """Find the checkpoint: as given, relative to the project root, or in checkpoints/."""
    p = Path(path)
    for cand in (p, PROJECT_ROOT / p, PROJECT_ROOT / "checkpoints" / p.name):
        if cand.is_file():
            return cand.resolve()
    raise SystemExit(f"SAM checkpoint not found: {path}. Download {CHECKPOINT_NAME} "
                     "(see docs/COLAB_ORGAN_EVAL.md) into checkpoints/ or the project root.")


def resolve_output_dir(arg: str | None, name: str) -> Path:
    """Default results/exploratory/<name>/; refuse any other location inside results/."""
    out = (EXPLORATORY_DIR / name) if arg is None else Path(arg)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out = out.resolve()
    results = (PROJECT_ROOT / "results").resolve()
    if out.is_relative_to(results) and not out.is_relative_to(EXPLORATORY_DIR.resolve()):
        raise SystemExit(f"Refusing to write to {out}: inside results/ only results/exploratory/ "
                         "may be used (the finalized spleen results must stay untouched).")
    return out


def thumb(gray_u8: np.ndarray) -> np.ndarray:
    """64x64 zero-mean unit-norm thumbnail, identical to run_evaluation._thumb (which reads the PNG)."""
    v = cv2.resize(gray_u8, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-8)


def load_engine(checkpoint: Path, device: str, seed: int):
    """Load SAM ViT-B through the spleen pipeline's SamEngine (strict state-dict load)."""
    import torch

    from src.baseline import SamEngine

    np.random.seed(seed)
    torch.manual_seed(seed)
    return SamEngine(checkpoint, device)


def run_box(engine, image_rgb: np.ndarray, box: np.ndarray, gt: np.ndarray) -> dict:
    """One box-prompted SAM prediction, exactly as BaselineSegmentor.predict_arrays."""
    from src.baseline import select_best_mask
    from src.metrics import compute_all_metrics

    with engine.lock:
        encode_ms = engine.set_image(image_rgb)
        t0 = time.perf_counter()
        masks, scores, _ = engine.predictor.predict(box=box.astype(np.float32), multimask_output=True)
        mask, score, idx = select_best_mask(masks, scores)
        prompt_ms = (time.perf_counter() - t0) * 1000.0
    res = compute_all_metrics(mask, gt, encode_ms + prompt_ms)
    res.update(mask=mask, sam_score=score, mask_index=idx, encode_ms=encode_ms, prompt_ms=prompt_ms)
    return res


def bbox(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)


def summarise_rows(rows: list[dict], unit_key: str) -> tuple[dict, list[dict]]:
    """Per-unit (volume/image) means, then mean ± std (ddof 0) over units; also slice-level."""
    ok = [r for r in rows if r["status"] == "success"]
    keys = (*METRIC_KEYS, "inference_ms")
    units: dict[str, list[dict]] = {}
    for r in ok:
        units.setdefault(r[unit_key], []).append(r)
    per_unit = [{unit_key: u, "n_slices": len(rs), **{k: float(np.mean([r[k] for r in rs])) for k in keys}}
                for u, rs in sorted(units.items())]
    summ: dict = {"n_rows": len(rows), "n_success": len(ok), "n_failed": len(rows) - len(ok),
                  "n_units": len(per_unit), "unit": unit_key}
    for k in keys:
        uv = np.array([u[k] for u in per_unit], dtype=float)
        sv = np.array([r[k] for r in ok], dtype=float)
        summ[f"{k}_mean"] = float(uv.mean()) if uv.size else None
        summ[f"{k}_std"] = float(uv.std(ddof=0)) if uv.size else None
        summ[f"slice_{k}_mean"] = float(sv.mean()) if sv.size else None
        summ[f"slice_{k}_std"] = float(sv.std(ddof=0)) if sv.size else None
    return summ, per_unit


def summary_line(label: str, s: dict) -> str:
    if not s.get("n_success"):
        return f"{label}: no successful predictions"
    return (f"{label}: Dice {s['dice_mean']:.3f}±{s['dice_std']:.3f} | IoU {s['iou_mean']:.3f} | "
            f"Prec {s['precision_mean']:.3f} | Rec {s['recall_mean']:.3f} | "
            f"BIoU {s['boundary_iou_mean']:.3f} | Time {s['inference_ms_mean']:.0f}ms")


def write_outputs(out_dir: Path, rows: list[dict], fields: list[str], meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_slice.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    meta = dict(meta, per_slice=[{k: r.get(k) for k in fields} for r in rows])
    (out_dir / "metrics.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


# ----- visualisation (matplotlib only) ------------------------------------- #
def _overlay(image_rgb: np.ndarray, mask: np.ndarray, rgb: tuple[int, int, int]) -> np.ndarray:
    from src.visualizer import create_overlay  # alpha 0.4 fill + 1 px contour, as in the spleen pipeline

    return create_overlay(image_rgb, mask, color=rgb, alpha=0.4)


def _draw_box(ax, box) -> None:
    from matplotlib.patches import Rectangle

    x0, y0, x1, y1 = [float(v) for v in box]
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=BOX_COLOR, linewidth=1.6))


def save_triptych(path: Path, image_rgb, gt, pred, box, title: str, panel1: str) -> None:
    """Original | GT overlay (green) | SAM prediction overlay (red) + prompt box (yellow)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    panels = ((image_rgb, panel1), (_overlay(image_rgb, gt, GT_RGB), "Ground truth (green)"),
              (_overlay(image_rgb, pred, PRED_RGB), "SAM prediction (red), box prompt (yellow)"))
    for ax, (img, t) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    _draw_box(axes[2], box)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def save_grid(path: Path, best: list[dict], worst: list[dict], caption: str) -> None:
    """2 x 5 grid: best 5 (top row) and worst 5 (bottom row); prediction red, GT contour green."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 5, figsize=(17, 8.4), layout="constrained")
    for row, items in enumerate((best, worst)):
        for col in range(5):
            ax = axes[row, col]
            ax.axis("off")
            if col >= len(items):
                continue
            it = items[col]
            img = _overlay(it["image"], it["pred"], PRED_RGB)
            contours, _ = cv2.findContours(it["gt"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, GT_RGB, 2)
            ax.imshow(img)
            _draw_box(ax, it["box"])
            ax.set_title(f"Dice {it['dice']:.3f}\n{it['label']}", fontsize=9)
    fig.suptitle(caption + "\nred = SAM prediction, green outline = ground truth, yellow = box prompt", fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


class Extremes:
    """Keep the images of the best and worst k predictions without holding every slice in RAM."""

    def __init__(self, k: int = 5):
        self.k, self.best, self.worst = k, [], []

    def add(self, item: dict) -> None:
        self.best = sorted(self.best + [item], key=lambda d: -d["dice"])[: self.k]
        self.worst = sorted(self.worst + [item], key=lambda d: d["dice"])[: self.k]


# --------------------------------------------------------------------------- #
# CT slice extraction (same transforms as src/preprocessing.py)
# --------------------------------------------------------------------------- #
@dataclass
class SliceInfo:
    case_id: int
    volume_id: str
    z: int
    fg_px: int
    box: np.ndarray
    thumb: np.ndarray


def prepare_slice(image_hu, label_slice, labels: tuple[int, ...], hu: tuple[float, float]):
    """Return (reason, image_u8, mask_u8). Same order of checks as validate_slice_pair, except
    that multi-label volumes are allowed (only the requested label(s) become foreground)."""
    if image_hu.shape != label_slice.shape:
        return "shape_mismatch", None, None
    image = resize_image(normalize_ct(orient_slice(image_hu), hu[0], hu[1]))
    lab = np.rint(orient_slice(label_slice)).astype(np.int32)
    mask = resize_mask(np.where(np.isin(lab, labels), FOREGROUND_VALUE, 0).astype(np.uint8))
    if float(image.std()) < MIN_IMAGE_STD:
        return "low_contrast", image, mask
    if int((mask > 0).sum()) < MIN_FG_PIXELS:
        return "no_foreground", image, mask
    return "ok", image, mask


def volume_id(path: Path) -> str:
    return path.name.replace(".nii.gz", "").replace(".nii", "")


def load_volume(img_path: Path, lbl_path: Path):
    import nibabel as nib

    img, lbl = nib.load(str(img_path)), nib.load(str(lbl_path))
    if img.shape != lbl.shape or len(img.shape) != 3:
        raise ValueError(f"{img_path.name}: image {img.shape} / label {lbl.shape} not matching 3-D volumes")
    # one decompression per volume, as in src.preprocessing.process_case
    return np.asarray(img.dataobj, dtype=np.float32), np.asarray(lbl.dataobj)


def iter_valid_slices(img_path, lbl_path, labels, hu, step, n_slices, seed, case_id, zs=None):
    """Yield (z, image_u8, mask_u8) for valid slices; also report exclusion counts via .excluded."""
    image_vol, label_vol = load_volume(img_path, lbl_path)
    candidates = range(0, image_vol.shape[2], step) if zs is None else zs
    valid = []
    excluded: dict[str, int] = {}
    for z in candidates:
        reason, image, mask = prepare_slice(image_vol[:, :, z], label_vol[:, :, z], labels, hu)
        if reason == "ok":
            valid.append((z, image, mask))
        else:
            excluded[reason] = excluded.get(reason, 0) + 1
    del image_vol, label_vol
    if zs is None and n_slices and len(valid) > n_slices:
        rng = np.random.default_rng([seed, case_id])
        keep = set(rng.choice(len(valid), n_slices, replace=False).tolist())
        excluded["over_n_slices_cap"] = len(valid) - n_slices
        valid = [v for i, v in enumerate(valid) if i in keep]
    return valid, excluded


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--organ", required=True, help='e.g. "liver", "pancreas", "lung_tumour"')
    ap.add_argument("--data_dir", required=True, help="MSD dataset root (imagesTr/, labelsTr/, dataset.json)")
    ap.add_argument("--checkpoint", default=CHECKPOINT_NAME)
    ap.add_argument("--label_idx", default="1", help='label value(s) to segment, e.g. "1" or "1,2"')
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n_slices", type=int, default=None,
                    help="max valid slices per volume (default: no cap, as in the spleen pipeline)")
    ap.add_argument("--slice_step", type=int, default=SLICE_STEP)
    ap.add_argument("--hu_min", type=float, default=HU_MIN)
    ap.add_argument("--hu_max", type=float, default=HU_MAX)
    ap.add_argument("--prompt", choices=("support_box", "gt_box"), default="support_box")
    ap.add_argument("--max_volumes", type=int, default=None, help="use only the first N volumes (quick runs)")
    ap.add_argument("--device", default="auto", help="cpu | cuda | auto")
    ap.add_argument("--output_dir", default=None, help="default: results/exploratory/<organ>/")
    ap.add_argument("--save_viz", action="store_true")
    ap.add_argument("--n_viz", type=int, default=10)
    ap.add_argument("--dry_run", action="store_true", help="extract/split/pair only; no SAM, writes nothing")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    labels = tuple(int(x) for x in str(a.label_idx).split(",") if x.strip())
    hu = (a.hu_min, a.hu_max)
    out_dir = resolve_output_dir(a.output_dir, a.organ)
    data_dir = Path(a.data_dir)
    if not data_dir.is_absolute():
        data_dir = (PROJECT_ROOT / data_dir) if (PROJECT_ROOT / data_dir).exists() else data_dir.resolve()
    pairs = find_case_pairs(data_dir)
    if a.max_volumes:
        pairs = pairs[: a.max_volumes]
    print(f"{a.organ}: {len(pairs)} volumes in {data_dir} | labels {labels} | HU {hu} | step {a.slice_step} "
          f"| prompt {a.prompt} | seed {a.seed}", flush=True)

    # ---- pass 1: valid slices, split, support bank (only boxes + thumbnails kept in RAM) ----
    infos: list[SliceInfo] = []
    excluded_total: dict[str, int] = {}
    failed_volumes: list[dict] = []
    for i, (cid, ip, lp) in enumerate(pairs, 1):
        try:
            valid, exc = iter_valid_slices(ip, lp, labels, hu, a.slice_step, a.n_slices, a.seed, cid)
        except Exception as e:  # noqa: BLE001 - recorded, never silently dropped
            failed_volumes.append({"volume": volume_id(ip), "error": f"{type(e).__name__}: {e}"})
            print(f"  [{i}/{len(pairs)}] {volume_id(ip)} FAILED: {e}", flush=True)
            continue
        for k, v in exc.items():
            excluded_total[k] = excluded_total.get(k, 0) + v
        for z, image, mask in valid:
            infos.append(SliceInfo(cid, volume_id(ip), z, int((mask > 0).sum()), bbox(mask > 0), thumb(image)))
        print(f"  [{i}/{len(pairs)}] {volume_id(ip)}: {len(valid)} valid slices", flush=True)
    if len({s.case_id for s in infos}) < 2:
        raise SystemExit("Fewer than two volumes with valid slices - cannot split support/query.")
    support_ids, query_ids = split_cases({s.case_id for s in infos}, SUPPORT_FRACTION, a.seed)
    support = sorted((s for s in infos if s.case_id in support_ids), key=lambda s: (s.case_id, s.z))
    query = sorted((s for s in infos if s.case_id in query_ids), key=lambda s: (s.case_id, s.z))
    bank = np.stack([s.thumb for s in support])
    partner = [support[int(np.argmax(bank @ q.thumb))] for q in query]
    print(f"split: {len(support_ids)} support volumes / {len(support)} slices, "
          f"{len(query_ids)} query volumes / {len(query)} slices | excluded {excluded_total}", flush=True)
    if a.dry_run:
        for q, s in list(zip(query, partner))[:5]:
            print(f"  e.g. query {q.volume_id} z{q.z} <- support {s.volume_id} z{s.z}")
        print("dry run: nothing written, SAM not loaded")
        return 0

    # ---- pass 2: SAM on query slices ----
    engine = load_engine(resolve_checkpoint(a.checkpoint), a.device, a.seed)
    rng = np.random.default_rng(a.seed)
    viz_idx = set(rng.choice(len(query), min(a.n_viz, len(query)), replace=False).tolist()) if a.save_viz else set()
    viz_dir = out_dir / "viz"
    ext = Extremes(5)
    rows: list[dict] = []
    by_case: dict[int, list[int]] = {}
    for n, q in enumerate(query):
        by_case.setdefault(q.case_id, []).append(n)
    paths = {cid: (ip, lp) for cid, ip, lp in pairs}
    hdr = f"{'Volume':<16}{'Slice':>6}{'Dice':>8}{'IoU':>8}{'Precision':>10}{'Recall':>8}{'BIoU':>8}{'Time(ms)':>10}"
    print(hdr + "\n" + "-" * len(hdr), flush=True)
    t_start = time.time()
    for cid, idxs in by_case.items():
        ip, lp = paths[cid]
        slices, _ = iter_valid_slices(ip, lp, labels, hu, a.slice_step, None, a.seed, cid, zs=[query[n].z for n in idxs])
        got = {z: (img, m) for z, img, m in slices}
        for n in idxs:
            q, s = query[n], partner[n]
            row = {"volume": q.volume_id, "slice": q.z, "support_volume": s.volume_id, "support_slice": s.z,
                   "prompt": a.prompt, "gt_px": q.fg_px, "status": "failed", "error": ""}
            try:
                image, mask = got[q.z]
                rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                gt = mask > 0
                box = s.box if a.prompt == "support_box" else q.box
                r = run_box(engine, rgb, box, gt)
                for k in (*METRIC_KEYS, "inference_ms"):
                    if not math.isfinite(float(r[k])):
                        raise ValueError(f"non-finite {k}")
                    row[k] = float(r[k])
                row.update(status="success", box_xyxy=[float(v) for v in box], sam_score=float(r["sam_score"]),
                           pred_px=int(r["mask"].sum()))
                label = f"{q.volume_id} z{q.z}"
                ext.add({"dice": row["dice"], "image": rgb, "gt": gt, "pred": r["mask"], "box": box, "label": label})
                if n in viz_idx:
                    save_triptych(viz_dir / f"{q.volume_id}_slice{q.z}_dice{row['dice']:.2f}.png", rgb, gt, r["mask"], box,
                                  f"{a.organ} | {label} | Dice {row['dice']:.3f} | prompt {a.prompt}",
                                  f"CT slice (HU window {hu[0]:.0f} to {hu[1]:.0f})")
                print(f"{q.volume_id:<16}{q.z:>6}" + "".join(f"{row[k]:>{w}.3f}" for k, w in
                      zip(TABLE_KEYS, (8, 8, 10, 8, 8))) + f"{row['inference_ms']:>10.0f}", flush=True)
            except Exception as e:  # noqa: BLE001
                row["error"] = f"{type(e).__name__}: {e}"
                print(f"{q.volume_id:<16}{q.z:>6}  FAILED {row['error']}", flush=True)
            rows.append(row)

    summ, per_vol = summarise_rows(rows, "volume")
    if a.save_viz and ext.best:
        save_grid(viz_dir / "grid.png", ext.best, ext.worst,
                  f"Best 5 (top) and Worst 5 (bottom) predictions — {a.organ.replace('_', ' ').upper()}")
    fields = ["volume", "slice", "support_volume", "support_slice", "prompt", "status", "error", *METRIC_KEYS,
              "inference_ms", "sam_score", "gt_px", "pred_px", "box_xyxy"]
    meta = {
        "organ": a.organ, "modality": "CT", "data_dir": str(data_dir), "label_idx": list(labels),
        "checkpoint": CHECKPOINT_NAME, "device": str(engine.device), "seed": a.seed,
        "protocol": {"prompt": a.prompt, "slice_step": a.slice_step, "hu_window": list(hu), "size": [512, 512],
                     "min_fg_pixels": MIN_FG_PIXELS, "n_slices_cap": a.n_slices, "split": "case-level 80/20",
                     "support_pairing": "nearest 64x64 thumbnail (cosine)" if a.prompt == "support_box" else "n/a",
                     "aggregation": "mean of per-volume means; std over volumes (ddof 0)"},
        "volumes_total": len(pairs), "failed_volumes": failed_volumes, "excluded_slices": excluded_total,
        "support_volumes": [f"case {c}" for c in support_ids], "query_volumes": [f"case {c}" for c in query_ids],
        "runtime_s": round(time.time() - t_start, 1), "summary": summ, "per_volume": per_vol,
    }
    write_outputs(out_dir, rows, fields, meta)
    print("-" * len(hdr))
    print(summary_line(a.organ.upper(), summ) + f"  (mean of {summ['n_units']} volume means; "
          f"{summ['n_success']}/{summ['n_rows']} slices ok)")
    print(f"saved: {out_dir / 'metrics.json'}" + (f" | viz: {viz_dir}" if a.save_viz else ""))
    return 0 if summ["n_success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
