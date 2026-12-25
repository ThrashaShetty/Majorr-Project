"""EXPLORATORY: all four frozen methods + uncertainty + simulated clicks on every organ / dataset.

Covers the consent-form objectives on each dataset (not only spleen):
  2/3/8  Baseline, Enhanced v2 (FoB: BPPC + BCM + SPR), A5 (adaptive selection) and Single-mask,
         using the repository's frozen classes unchanged (BaselineSegmentor, FoBPipeline);
  4      uncertainty scores (multimask entropy / disagreement, K-perturbation variance) for Baseline and A5,
         and their Spearman correlation with Dice;
  5      Dice after 0..N simulated positive/negative clicks for Baseline and A5;
  7      Dice, IoU, Precision, Recall, Boundary IoU and inference time for every method.

Slices, split and support pairing are taken UNCHANGED from evaluate_organ.py / evaluate_skin.py (imported), so
the Baseline numbers must reproduce the earlier exploratory runs; the script prints that check.
Method semantics are identical to backend/extensions/service.py and experiments/exploratory/v3_uncertainty_and_clicks.py:
  baseline : support-mask bounding box -> SAM multimask -> best mask
  enhanced : FoBPipeline(mode="enhanced") (Enhanced v2)
  a5       : baseline if 0.5 <= baseline_px / support_px <= 2.0, else enhanced
  single   : Enhanced v2 prompts with multimask_output=False

Usage (project root, SAM checkpoint in checkpoints/):
  python -B evaluate_methods.py --organ spleen      --data_dir data/Task09_Spleen/ --label_idx 1
  python -B evaluate_methods.py --organ liver       --data_dir data/Task03_Liver/  --label_idx 1,2
  python -B evaluate_methods.py --organ pancreas    --data_dir data/Task07_Pancreas/ --label_idx 1,2
  python -B evaluate_methods.py --organ lung_tumour --data_dir data/Task06_Lung/   --label_idx 1
  python -B evaluate_methods.py --organ skin        --data_dir data/kaggle_skin --dataset kaggle_ph2
  add --dry_run to check slices/pairs without SAM; --max_queries N for a quick test.
Writes only to results/exploratory/methods_<organ>_<UTC stamp>/.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.dont_write_bytecode = True

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import evaluate_organ as EO  # noqa: E402
from src import DEFAULT_SEED  # noqa: E402
from src.metrics import METRIC_KEYS, compute_all_metrics, dice_score  # noqa: E402
from src.preprocessing import SUPPORT_FRACTION, find_case_pairs, load_image_rgb, split_cases  # noqa: E402

METHODS = ("baseline", "enhanced", "a5", "single")
A5_LO, A5_HI = 0.5, 2.0
# Baseline per-unit mean Dice of the earlier exploratory runs (evaluate_organ.py / evaluate_skin.py, same protocol)
EXPECTED_BASELINE = {"spleen": 0.4189, "liver": 0.6462, "pancreas": 0.2981, "lung_tumour": 0.0110, "skin": 0.8293}
UNC_KEYS = ("entropy_score", "disagreement_score", "variance_score")


# --------------------------------------------------------------------------- data (unchanged pairing)
def ct_queries(a, labels, hu):
    """Pass 1 of evaluate_organ.main, unchanged: valid slices, case split, nearest-thumbnail partner."""
    pairs = find_case_pairs(a.data_dir)
    if a.max_volumes:
        pairs = pairs[: a.max_volumes]
    infos, excluded = [], {}
    for i, (cid, ip, lp) in enumerate(pairs, 1):
        valid, exc = EO.iter_valid_slices(ip, lp, labels, hu, a.slice_step, None, a.seed, cid)
        for k, v in exc.items():
            excluded[k] = excluded.get(k, 0) + v
        for z, image, mask in valid:
            infos.append(EO.SliceInfo(cid, EO.volume_id(ip), z, int((mask > 0).sum()), EO.bbox(mask > 0), EO.thumb(image)))
        print(f"  [{i}/{len(pairs)}] {EO.volume_id(ip)}: {len(valid)} valid slices", flush=True)
    support_ids, query_ids = split_cases({s.case_id for s in infos}, SUPPORT_FRACTION, a.seed)
    support = sorted((s for s in infos if s.case_id in support_ids), key=lambda s: (s.case_id, s.z))
    query = sorted((s for s in infos if s.case_id in query_ids), key=lambda s: (s.case_id, s.z))
    bank = np.stack([s.thumb for s in support])
    partner = [support[int(np.argmax(bank @ q.thumb))] for q in query]
    print(f"split: {len(support_ids)} support volumes / {len(support)} slices, {len(query_ids)} query volumes / "
          f"{len(query)} slices | excluded {excluded}", flush=True)
    meta = {"volumes_total": len(pairs), "support_volumes": len(support_ids), "query_volumes": len(query_ids),
            "excluded_slices": excluded}
    return pairs, query, partner, meta


def ct_slices(pairs, needed, labels, hu, a):
    """Load only the needed (case_id, z) slices, one volume at a time -> {(cid, z): (rgb, mask)}."""
    paths = {cid: (ip, lp) for cid, ip, lp in pairs}
    by_case: dict[int, list[int]] = {}
    for cid, z in needed:
        by_case.setdefault(cid, []).append(z)
    out = {}
    for n, (cid, zs) in enumerate(sorted(by_case.items()), 1):
        ip, lp = paths[cid]
        got, _ = EO.iter_valid_slices(ip, lp, labels, hu, a.slice_step, None, a.seed, cid, zs=sorted(set(zs)))
        for z, img, m in got:
            out[(cid, z)] = (cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), (m > 0).astype(np.uint8))
        if n % 10 == 0 or n == len(by_case):
            print(f"  loaded {n}/{len(by_case)} volumes ({len(out)} slices)", flush=True)
    return out


def skin_items(a):
    """Pass 1 of evaluate_skin.main, unchanged: leave-one-image-out nearest thumbnail partner."""
    import evaluate_skin as ES
    cases = {"ph2": ES.find_ph2, "kaggle_ph2": ES.find_kaggle_ph2, "isic2018": ES.find_isic}[a.dataset](a.data_dir)
    info = []
    for cid, ip, mp in cases:
        img, m = load_image_rgb(ip), ES.load_mask(mp)
        if img.shape[:2] != m.shape or int(m.sum()) == 0:
            continue
        info.append({"id": cid, "img": ip, "mask": mp, "hw": m.shape, "thumb": EO.thumb(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))})
    bank = np.stack([d["thumb"] for d in info])
    partner = []
    for k, d in enumerate(info):
        sim = bank @ d["thumb"]
        sim[k] = -np.inf
        partner.append(info[int(np.argmax(sim))])
    print(f"skin: {len(info)} images (of {len(cases)}) | dataset {a.dataset}", flush=True)
    return info, partner, ES.load_mask


# --------------------------------------------------------------------------- one query, all methods
def run_all(eng, base, enh, q, gt, s, smask, k, n_clicks, seed):
    from src.extensions import refinement as R
    from src.extensions import uncertainty as U
    predict = eng.predictor.predict
    hw = q.shape[:2]
    gtb = gt > 0
    out: dict = {}
    eng.invalidate()
    rb = base.predict_arrays(q, smask, gt)                         # frozen Baseline (sets the query embedding)
    box = EO.bbox(smask > 0)
    lg, sc, low = predict(box=box, multimask_output=True, return_logits=True)
    bi = int(np.argmax(sc))
    b_mask, b_low = lg[bi] > 0, low[bi:bi + 1]
    out["baseline_mask_matches_frozen"] = bool(np.array_equal(b_mask, rb["mask"]))
    out["baseline"] = {**{m: float(rb[m]) for m in METRIC_KEYS}, "inference_ms": float(rb["inference_ms"]), "mask": rb["mask"]}
    ratio = int(rb["mask"].sum()) / max(1, int((smask > 0).sum()))
    keep_box = A5_LO <= ratio <= A5_HI
    b_unc = U.slice_uncertainty(predict, {"box": box}, hw, k=k, seed=seed)
    b_clk = R.simulate(predict, b_mask, gtb, n_clicks, box=box, initial_low_res=b_low)

    re_ = enh.predict_arrays(q, s, smask, gt)                     # frozen Enhanced v2 (embeds support, then query)
    out["enhanced"] = {**{m: float(re_[m]) for m in METRIC_KEYS}, "inference_ms": float(re_["inference_ms"]), "mask": re_["mask"]}
    c = re_["config"]
    e_prompt = {"box": np.array(c["box_xyxy"], np.float32)}
    if c["points_xy"]:
        e_prompt.update(point_coords=np.array(c["points_xy"], np.float32), point_labels=np.array(c["point_labels"], np.int32))
    t0 = time.perf_counter()
    sl, ss, _ = predict(multimask_output=False, return_logits=True, **e_prompt)
    s_ms = (time.perf_counter() - t0) * 1000.0
    s_mask = np.asarray(sl)[0] > 0
    # Single-mask time = Enhanced v2 prompt generation + encoding (shared) + its own single-mask decode
    out["single"] = {**compute_all_metrics(s_mask, gt, float(re_["inference_ms"]) + s_ms), "mask": s_mask}
    out["single"] = {kk: (float(v) if kk != "mask" else v) for kk, v in out["single"].items()}

    if keep_box:
        a_prompt, a_mask, a_low = {"box": box}, b_mask, b_low
        out["a5"] = {**{m: out["baseline"][m] for m in METRIC_KEYS}, "inference_ms": out["baseline"]["inference_ms"], "mask": rb["mask"]}
    else:
        lg2, sc2, lw2 = predict(multimask_output=True, return_logits=True, **e_prompt)
        ai = int(np.argmax(sc2))
        a_prompt, a_mask, a_low = e_prompt, lg2[ai] > 0, lw2[ai:ai + 1]
        out["a5"] = {**{m: out["enhanced"][m] for m in METRIC_KEYS},
                     "inference_ms": out["baseline"]["inference_ms"] + out["enhanced"]["inference_ms"], "mask": re_["mask"]}
    a_unc = b_unc if keep_box else U.slice_uncertainty(predict, a_prompt, hw, k=k, seed=seed)
    a_clk = R.simulate(predict, a_mask, gtb, n_clicks, box=a_prompt.get("box"), initial_low_res=a_low)
    out.update(a5_choice="box" if keep_box else "enhanced", a5_ratio=ratio, n_points=int(c.get("n_points_used", 0)),
               box=box, e_prompt=e_prompt)
    for tag, u, cl in (("baseline", b_unc, b_clk), ("a5", a_unc, a_clk)):
        out[f"{tag}_unc"] = {kk: float(u[kk]) for kk in UNC_KEYS}
        out[f"{tag}_clicks"] = [float(d) for d in cl["dice_by_clicks"]]
    return out


# --------------------------------------------------------------------------- statistics
def per_unit(rows, unit, key):
    units: dict[str, list[float]] = {}
    for r in rows:
        units.setdefault(r[unit], []).append(r[key])
    return {u: float(np.mean(v)) for u, v in units.items()}


def paired_tests(rows, unit):
    from scipy.stats import wilcoxon
    base = per_unit(rows, unit, "baseline_dice")
    res, ps = {}, []
    for m in ("enhanced", "a5", "single"):
        other = per_unit(rows, unit, f"{m}_dice")
        d = np.array([other[u] - base[u] for u in base])
        if np.allclose(d, 0):
            p = 1.0
        else:
            p = float(wilcoxon(d, zero_method="wilcox").pvalue)
        res[m] = {"mean_diff_vs_baseline": float(d.mean()), "n_units": int(d.size), "wilcoxon_p": p}
        ps.append((m, p))
    # Holm correction over the three comparisons
    ps.sort(key=lambda t: t[1])
    running = 0.0
    for i, (m, p) in enumerate(ps):
        running = max(running, min(1.0, (len(ps) - i) * p))
        res[m]["holm_p"] = running
    return res


def spearman(x, y):
    from scipy.stats import spearmanr
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {"rho": None, "p": None, "n": int(len(x))}
    r = spearmanr(x, y)
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(len(x))}


# --------------------------------------------------------------------------- figure
def save_panel(path, img, gt, masks, box, e_prompt, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.4))
    axes[0].imshow(EO._overlay(img, gt, EO.GT_RGB))
    axes[0].set_title("Ground truth (green)", fontsize=10)
    for ax, (name, (m, d)) in zip(axes[1:], masks.items()):
        ax.imshow(EO._overlay(img, m, EO.PRED_RGB))
        ax.set_title(f"{name}  Dice {d:.3f}", fontsize=10)
        EO._draw_box(ax, box if name in ("Baseline",) else e_prompt["box"])
        if name in ("Enhanced v2 (FoB)", "Single-mask") and "point_coords" in e_prompt:
            pc, pl = e_prompt["point_coords"], e_prompt["point_labels"]
            ax.scatter(pc[pl == 0, 0], pc[pl == 0, 1], c="cyan", s=14, marker="x", label="negative")
            ax.scatter(pc[pl == 1, 0], pc[pl == 1, 1], c="lime", s=22, marker="+", label="positive")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=EO.DPI)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--organ", required=True, choices=("spleen", "liver", "pancreas", "lung_tumour", "skin"))
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--label_idx", default="1")
    ap.add_argument("--dataset", default="kaggle_ph2", choices=("ph2", "kaggle_ph2", "isic2018"), help="skin only")
    ap.add_argument("--checkpoint", default=EO.CHECKPOINT_NAME)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--slice_step", type=int, default=EO.SLICE_STEP)
    ap.add_argument("--max_volumes", type=int, default=None)
    ap.add_argument("--max_queries", type=int, default=None, help="quick test: only the first N queries")
    ap.add_argument("--k", type=int, default=8, help="perturbations for the variance uncertainty")
    ap.add_argument("--n_clicks", type=int, default=5)
    ap.add_argument("--n_viz", type=int, default=8)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args(argv)
    a.data_dir = Path(a.data_dir) if Path(a.data_dir).is_absolute() else (PROJECT_ROOT / a.data_dir)
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    labels = tuple(int(x) for x in str(a.label_idx).split(",") if x.strip())
    hu = (EO.HU_MIN, EO.HU_MAX)
    is_skin = a.organ == "skin"
    unit = "image" if is_skin else "volume"
    print(f"{a.organ}: data {a.data_dir} | labels {labels} | methods {METHODS} | k {a.k} | clicks {a.n_clicks}", flush=True)

    if is_skin:
        info, partner, load_mask = skin_items(a)
        items = list(zip(info, partner))
        data_meta = {"images_total": len(info), "dataset": a.dataset}
    else:
        pairs, query, partner, data_meta = ct_queries(a, labels, hu)
        items = list(zip(query, partner))
    if a.max_queries:
        items = items[: a.max_queries]
    if a.dry_run:
        print(f"dry run: {len(items)} queries would be evaluated with {len(METHODS)} methods; SAM not loaded")
        return 0

    if not is_skin:
        needed = {(q.case_id, q.z) for q, _ in items} | {(s.case_id, s.z) for _, s in items}
        print(f"loading {len(needed)} query + support slices ...", flush=True)
        cache = ct_slices(pairs, needed, labels, hu, a)

    import torch
    from src.baseline import BaselineSegmentor
    from src.fob.fob_pipeline import FoBPipeline
    eng = EO.load_engine(EO.resolve_checkpoint(a.checkpoint), a.device, a.seed)
    base = BaselineSegmentor(engine=eng)
    enh = FoBPipeline(engine=eng, mode="enhanced", uncertainty="none", seed=a.seed)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = EO.resolve_output_dir(None, f"methods_{a.organ}_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(a.seed)
    viz_idx = set(rng.choice(len(items), min(a.n_viz, len(items)), replace=False).tolist())

    rows, failed, mismatches = [], [], 0
    t_start = time.time()
    for n, (qd, sd) in enumerate(items):
        if is_skin:
            q, gt = load_image_rgb(qd["img"]), (load_mask(qd["mask"]) > 0).astype(np.uint8)
            s, smask = load_image_rgb(sd["img"]), (load_mask(sd["mask"]) > 0).astype(np.uint8)
            if s.shape[:2] != q.shape[:2]:          # same rule as evaluate_skin: support box in query coordinates
                s = cv2.resize(s, (q.shape[1], q.shape[0]), interpolation=cv2.INTER_LINEAR)
                smask = cv2.resize(smask, (q.shape[1], q.shape[0]), interpolation=cv2.INTER_NEAREST)
            uid, label, sid = qd["id"], qd["id"], sd["id"]
        else:
            q, gt = cache[(qd.case_id, qd.z)]
            s, smask = cache[(sd.case_id, sd.z)]
            uid, label, sid = qd.volume_id, f"{qd.volume_id} z{qd.z}", f"{sd.volume_id} z{sd.z}"
        t0 = time.perf_counter()
        try:
            r = run_all(eng, base, enh, q, gt, s, smask, a.k, a.n_clicks, a.seed)
        except Exception as e:  # noqa: BLE001 - recorded, never silently dropped
            failed.append({"query": label, "error": f"{type(e).__name__}: {e}"})
            print(f"{n + 1:4d}/{len(items)} {label} FAILED {type(e).__name__}: {e}", flush=True)
            continue
        mismatches += int(not r["baseline_mask_matches_frozen"])
        row = {unit: uid, "query": label, "support": sid, "gt_px": int((gt > 0).sum()),
               "a5_choice": r["a5_choice"], "a5_ratio": r["a5_ratio"], "n_points": r["n_points"]}
        for m in METHODS:
            for kk in (*METRIC_KEYS, "inference_ms"):
                v = float(r[m][kk])
                row[f"{m}_{kk}"] = v if math.isfinite(v) else None
        for tag in ("baseline", "a5"):
            for kk, v in r[f"{tag}_unc"].items():
                row[f"{tag}_{kk}"] = v
            for i, d in enumerate(r[f"{tag}_clicks"]):
                row[f"{tag}_dice_click{i}"] = d
        row["seconds"] = round(time.perf_counter() - t0, 2)
        rows.append(row)
        if n in viz_idx:
            save_panel(out_dir / "viz" / f"{label.replace(' ', '_')}.png", q, gt > 0,
                       {"Baseline": (r["baseline"]["mask"], row["baseline_dice"]),
                        "Enhanced v2 (FoB)": (r["enhanced"]["mask"], row["enhanced_dice"]),
                        "A5": (r["a5"]["mask"], row["a5_dice"]),
                        "Single-mask": (r["single"]["mask"], row["single_dice"])},
                       r["box"], r["e_prompt"], f"{a.organ} | {label} | support {sid}")
        print(f"{n + 1:4d}/{len(items)} {label:<22} base={row['baseline_dice']:.3f} enh={row['enhanced_dice']:.3f} "
              f"a5={row['a5_dice']:.3f} single={row['single_dice']:.3f} H={row['baseline_entropy_score']:.3f} "
              f"clicks5={row[f'baseline_dice_click{a.n_clicks}']:.3f} t={row['seconds']}s", flush=True)

    if not rows:
        print("no successful queries")
        return 2
    with (out_dir / "per_query.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # summaries: per method, mean over units (volumes / images) and std over units, plus slice-level
    summary: dict = {}
    for m in METHODS:
        mrows = [{unit: r[unit], "status": "success", **{kk: r[f"{m}_{kk}"] for kk in (*METRIC_KEYS, "inference_ms")}}
                 for r in rows if r[f"{m}_dice"] is not None]
        summary[m], _ = EO.summarise_rows(mrows, unit)
    stats = paired_tests(rows, unit)
    corr = {}
    for tag in ("baseline", "a5"):
        dice = np.array([r[f"{tag}_dice"] if tag == "baseline" else r["a5_dice"] for r in rows])
        for kk in UNC_KEYS:
            x = np.array([r[f"{tag}_{kk}"] for r in rows])
            pu_x, pu_d = per_unit(rows, unit, f"{tag}_{kk}"), per_unit(rows, unit, f"{tag}_dice")
            corr[f"{tag}_{kk}"] = {"slice_level": spearman(x, dice),
                                   "unit_level": spearman(np.array(list(pu_x.values())), np.array([pu_d[u] for u in pu_x]))}
    clicks = {tag: [float(np.mean([r[f"{tag}_dice_click{i}"] for r in rows])) for i in range(a.n_clicks + 1)]
              for tag in ("baseline", "a5")}
    exp = EXPECTED_BASELINE.get(a.organ)
    got = summary["baseline"]["dice_mean"]
    repro = {"expected_baseline_dice": exp, "this_run_baseline_dice": got,
             "matches": None if (exp is None or a.max_queries or a.max_volumes) else abs(got - exp) < 0.005}
    meta = {"label": "EXPLORATORY - multi-organ extension of the frozen spleen protocol", "organ": a.organ,
            "data_dir": str(a.data_dir), "label_idx": list(labels), "device": str(eng.device), "seed": a.seed,
            "k_perturbations": a.k, "n_clicks": a.n_clicks, "unit": unit, **data_meta,
            "n_queries": len(items), "n_success": len(rows), "failed": failed,
            "baseline_mask_mismatches_vs_frozen": mismatches, "reproduces_earlier_baseline": repro,
            "a5_used_box_fraction": float(np.mean([r["a5_choice"] == "box" for r in rows])),
            "summary": summary, "paired_vs_baseline": stats, "uncertainty_vs_dice": corr, "mean_dice_by_clicks": clicks,
            "runtime_s": round(time.time() - t_start, 1)}
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")

    names = {"baseline": "Baseline", "enhanced": "Enhanced v2 (FoB)", "a5": "A5 (adaptive)", "single": "Single-mask"}
    lines = [f"{a.organ.upper()} - all methods ({len(rows)} queries, {summary['baseline']['n_units']} {unit}s; "
             f"mean of per-{unit} means ± std over {unit}s)", "=" * 100,
             f"{'Method':<20}{'Dice':>16}{'IoU':>8}{'Prec':>8}{'Rec':>8}{'BIoU':>8}{'Time ms':>10}"
             f"{'Δ Dice vs Base':>16}{'Holm p':>9}"]
    for m in METHODS:
        s = summary[m]
        st = stats.get(m, {})
        lines.append(f"{names[m]:<20}{s['dice_mean']:>9.3f}±{s['dice_std']:.3f}{s['iou_mean']:>8.3f}{s['precision_mean']:>8.3f}"
                     f"{s['recall_mean']:>8.3f}{s['boundary_iou_mean']:>8.3f}{s['inference_ms_mean']:>10.0f}"
                     + (f"{st['mean_diff_vs_baseline']:>+16.3f}{st['holm_p']:>9.3g}" if st else f"{'—':>16}{'':>9}"))
    lines += ["", f"A5 kept the Baseline box on {meta['a5_used_box_fraction'] * 100:.0f}% of queries.",
              f"Mean Dice after 0..{a.n_clicks} simulated clicks: Baseline "
              + " → ".join(f"{d:.3f}" for d in clicks["baseline"]) + " | A5 " + " → ".join(f"{d:.3f}" for d in clicks["a5"]),
              "Uncertainty vs Dice (Spearman rho, slice level / unit level):"]
    for key, v in corr.items():
        sl, ul = v["slice_level"], v["unit_level"]
        fmt = lambda d: "n/a" if d["rho"] is None else f"{d['rho']:+.3f} (p={d['p']:.2g}, n={d['n']})"  # noqa: E731
        lines.append(f"  {key:<30} {fmt(sl)} / {fmt(ul)}")
    lines += ["", f"Reproduction check: Baseline Dice {got:.4f} vs earlier run {exp} -> "
              + {True: "MATCH", False: "DIFFERENT - check before reporting", None: "not checked (subset run)"}[repro["matches"]],
              f"Frozen-Baseline mask mismatches: {mismatches} | failed queries: {len(failed)} | runtime {meta['runtime_s']} s"]
    report = "\n".join(lines)
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    print("\n" + report + f"\n\nsaved: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
