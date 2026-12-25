"""Build the data file and images for frontend/results.html from the exploratory result folders.

Reads (read-only) the newest run of each kind under --results (default results/exploratory/):
  methods_<organ>_<stamp>/summary.json + viz/*.png   (evaluate_methods.py: 4 methods, uncertainty, clicks)
  <stamp>_v3_unc_clicks/summary.json                  (spleen v3 held-out uncertainty + clicks study)
  <stamp>_dashboard_e2e/evidence.json + *.png         (real-SAM dashboard end-to-end check)
Writes:
  frontend/results_data.js          (window.RESULTS = {...}; a .js file so the page also works from file://)
  frontend/results_assets/...       (example images, re-encoded as JPEG to keep the repository small)
The confirmatory spleen v3 and external TotalSegmentator numbers are copied from results/v3/REPORT.md and
docs/OBJECTIVES_STATUS.md (frozen analyses), not recomputed here.

Usage: python -B tools/build_results_page.py [--results results/exploratory]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FRONT = ROOT / "frontend"
ORGANS = [  # display order: easiest -> hardest target
    ("skin", "Skin lesions", "PH2 (Kaggle copy, 384×384)", "Dermoscopy (RGB)"),
    ("liver", "Liver", "MSD Task03 (labels 1+2)", "CT"),
    ("spleen", "Spleen", "MSD Task09", "CT"),
    ("pancreas", "Pancreas", "MSD Task07 (labels 1+2)", "CT"),
    ("lung_tumour", "Lung tumour", "MSD Task06 (label 1 = tumour)", "CT"),
]
METRICS = ("dice", "iou", "precision", "recall", "boundary_iou", "inference_ms")

# Frozen confirmatory results (copied, not recomputed): results/v3/REPORT.md and docs/OBJECTIVES_STATUS.md
CONFIRMATORY = {
    "spleen_v3": {"title": "Spleen held-out study (v3)", "n": "33 patients, 156 slices",
                  "dice": {"baseline": 0.494, "enhanced": 0.329, "a5": 0.518, "single": 0.307},
                  "tests": [["Enhanced v2 vs Baseline", "−0.165", "6e-4"], ["A5 vs Baseline (primary)", "+0.024", "0.289"]],
                  "source": "results/v3/REPORT.md"},
    "external": {"title": "External CT (TotalSegmentator, Basel)", "n": "74 patients",
                 "dice": {"baseline": 0.452, "enhanced": 0.289, "a5": 0.450, "single": 0.288},
                 "tests": [["Enhanced v2 vs Baseline", "−0.163", "4e-8"], ["A5 vs Baseline", "−0.002", "1.0"]],
                 "source": "results/external_ts/analysis/phaseB_20261124T052029Z/"},
}


def newest(base: Path, pattern: str) -> Path | None:
    runs = sorted(base.glob(pattern))
    return runs[-1] if runs else None


def to_jpg(src: Path, dst: Path, width: int) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(dst, "JPEG", quality=84)
    return dst.relative_to(FRONT).as_posix()


def r(x, n=4):
    return None if x is None else round(float(x), n)


def rho_p(d: dict) -> dict:
    """Round rho for display; keep p unrounded (small p-values must not become 0)."""
    return {"rho": r(d.get("rho")), "p": None if d.get("p") is None else float(f"{d['p']:.3g}"), "n": d.get("n")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results/exploratory"))
    a = ap.parse_args()
    base = Path(a.results)
    assets = FRONT / "results_assets"
    if assets.exists():
        shutil.rmtree(assets)
    data: dict = {"organs": [], "confirmatory": CONFIRMATORY}

    for key, name, dataset, modality in ORGANS:
        run = newest(base, f"methods_{key}_*")
        if run is None:
            print(f"missing run for {key}")
            continue
        s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        if s.get("n_queries") and s["n_queries"] < 10:
            print(f"warning: {run.name} looks like a test run ({s['n_queries']} queries)")
        methods = {m: {k: r(s["summary"][m][f"{k}_mean"]) for k in METRICS} |
                   {"dice_std": r(s["summary"][m]["dice_std"])} for m in ("baseline", "enhanced", "a5", "single")}
        tests = {m: {"diff": r(v["mean_diff_vs_baseline"]), "holm_p": v["holm_p"]} for m, v in s["paired_vs_baseline"].items()}
        unc = {k: {"slice": rho_p(v["slice_level"]), "unit": rho_p(v["unit_level"])} for k, v in s["uncertainty_vs_dice"].items()}
        imgs = []
        for p in sorted((run / "viz").glob("*.png")):
            imgs.append({"src": to_jpg(p, assets / key / (p.stem + ".jpg"), 1600), "label": p.stem.replace("_z", " z")})
        unit = s["unit"]
        n_units = s["summary"]["baseline"]["n_units"]
        data["organs"].append({
            "key": key, "name": name, "dataset": dataset, "modality": modality, "unit": unit,
            "n_units": n_units, "n_queries": s["n_success"],
            "split": (f"{s.get('support_volumes')} support / {s.get('query_volumes')} query patients"
                      if unit == "volume" else "leave-one-image-out (each image is a query once)"),
            "methods": methods, "tests": tests, "uncertainty": unc,
            "clicks": {t: [r(d) for d in v] for t, v in s["mean_dice_by_clicks"].items()},
            "a5_box_fraction": r(s["a5_used_box_fraction"], 3),
            "repro": s["reproduces_earlier_baseline"], "mismatches": s["baseline_mask_mismatches_vs_frozen"],
            "failed": len(s["failed"]), "run": run.name, "images": imgs,
        })
        print(f"{key:<12} {run.name}  baseline {methods['baseline']['dice']}  images {len(imgs)}")

    v3 = newest(base, "*_v3_unc_clicks")
    if v3:
        s = json.loads((v3 / "summary.json").read_text(encoding="utf-8"))
        data["spleen_v3_exploratory"] = {
            "run": v3.name, "n_slices": s["n_slices"], "n_patients": s["n_patients"],
            "mismatches": s["baseline_mask_mismatches_vs_frozen"],
            "correlations": {k.replace("_vs_dice", ""): {lvl: rho_p(d) for lvl, d in v.items()} for k, v in s["correlations"].items()},
            "clicks": {t: [r(v[f"click{i}"]["patient_mean_dice"]) for i in range(6)] for t, v in s["clicks"].items()},
        }
    dash = newest(base, "*_dashboard_e2e")
    if dash:
        e = json.loads((dash / "evidence.json").read_text(encoding="utf-8"))
        pics = {}
        for nm in ("baseline_query", "baseline_support", "baseline_overlay", "baseline_entropy", "baseline_variance",
                   "enhanced_overlay", "a5_overlay", "single_overlay", "baseline_refined_click1", "baseline_refined_click2"):
            p = dash / f"{nm}.png"
            if p.exists():
                pics[nm] = to_jpg(p, assets / "dashboard" / f"{nm}.jpg", 700)
        data["dashboard_test"] = {"run": dash.name, "passed": e["passed"], "total": e["total"],
                                  "checks": [[c["check"], c["ok"]] for c in e["checks"]], "images": pics,
                                  "support": e["support"], "query": e["query"],
                                  "dice": {m: r((v.get("metrics") or {}).get("dice")) for m, v in e["runs"].items()},
                                  "refine": next((c["detail"] for c in e["checks"] if c["check"].startswith("refine")), None)}

    (FRONT / "results_data.js").write_text(
        "// Generated by tools/build_results_page.py from results/exploratory/ - do not edit by hand.\n"
        "window.RESULTS = " + json.dumps(data, ensure_ascii=False, indent=1) + ";\n", encoding="utf-8")
    size = sum(p.stat().st_size for p in assets.rglob("*")) / 1e6
    print(f"wrote frontend/results_data.js and {sum(1 for _ in assets.rglob('*.jpg'))} images ({size:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
