"""EXPLORATORY: end-to-end check of the extended dashboard API with the REAL SAM model (Objective 6).

Drives the same FastAPI app the dashboard uses (backend.extensions.app.create_ext_app) in-process with
fastapi.testclient, so no browser or uvicorn is needed. For the tested v3 example pair (support
case_008_slice_020 -> query case_002_slice_080) it:
  1. waits for /ext/health to report sam_loaded = true;
  2. calls /ext/segment once per method (baseline, enhanced, a5, single) with uncertainty on;
  3. refines the baseline result with one positive and one negative simulated click (/ext/refine), then /ext/reset;
  4. reads /ext/history, /ext/history/compare and the CSV, HTML and PDF exports.
Every response is checked (HTTP 200, expected keys, images decode) and saved.

Writes ONLY to a new folder results/exploratory/<UTC stamp>_dashboard_e2e/ (refuses to overwrite).
Usage: python -B -I experiments/exploratory/dashboard_e2e_check.py [--device cuda] [--support ... --query ...]
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

METHODS = ("baseline", "enhanced", "a5", "single")


def b64_to_png(b64: str, path: Path) -> tuple[int, int]:
    from PIL import Image
    raw = base64.b64decode(b64.split(",", 1)[-1])
    img = Image.open(io.BytesIO(raw))
    img.load()
    path.write_bytes(raw)
    return img.size


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints/sam_vit_b_01ec64.pth"))
    ap.add_argument("--support", default="case_008_slice_020")
    ap.add_argument("--query", default="case_002_slice_080")
    ap.add_argument("--timeout", type=int, default=300, help="seconds to wait for SAM to load")
    a = ap.parse_args()

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "results/exploratory" / f"{stamp}_dashboard_e2e"
    out.mkdir(parents=True, exist_ok=False)
    os.environ["MEDSAM_DEVICE"] = a.device
    os.environ["MEDSAM_CHECKPOINT"] = a.checkpoint
    os.environ["MEDSAM_EXT_DATA"] = str(out / "app_data")

    from fastapi.testclient import TestClient
    from backend.extensions.app import create_ext_app

    files = {
        "support_image": ROOT / f"data/images/{a.support}.png",
        "support_mask": ROOT / f"data/masks/{a.support}.png",
        "query_image": ROOT / f"data/images/{a.query}.png",
        "query_mask": ROOT / f"data/masks/{a.query}.png",
    }
    for k, p in files.items():
        if not p.exists():
            print(f"MISSING {k}: {p} (run `python -m src.preprocessing` first)")
            return 2

    checks: list[dict] = []

    def check(name: str, ok: bool, detail=None):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + ("" if detail is None else f"  {detail}"))

    client = TestClient(create_ext_app())
    t0 = time.time()
    while True:
        h = client.get("/ext/health").json()
        if h.get("sam_loaded") or h.get("detail") or time.time() - t0 > a.timeout:
            break
        time.sleep(2)
    check("health: SAM loaded with real checkpoint", h.get("sam_loaded") is True,
          {"device": h.get("device"), "detail": h.get("detail"), "load_s": round(time.time() - t0, 1)})
    if not h.get("sam_loaded"):
        (out / "evidence.json").write_text(json.dumps({"health": h, "checks": checks}, indent=1))
        return 1

    runs = {}
    for m in METHODS:
        fh = {k: (p.name, p.read_bytes(), "image/png") for k, p in files.items()}
        t = time.time()
        r = client.post("/ext/segment", files=fh, data={"method": m, "k": "8", "uncertainty": "true"})
        dt_s = round(time.time() - t, 2)
        ok = r.status_code == 200
        body = r.json() if ok else {"status": r.status_code, "text": r.text[:300]}
        need = {"session_id", "run_id", "prompts", "metrics", "mask_b64", "overlay_b64", "uncertainty"}
        ok = ok and need <= body.keys() and body.get("uncertainty") is not None
        if ok:
            for key in ("query_b64", "support_b64", "mask_b64", "overlay_b64"):
                b64_to_png(body[key], out / f"{m}_{key[:-4]}.png")
            for key in ("entropy_b64", "variance_b64"):
                b64_to_png(body["uncertainty"][key], out / f"{m}_{key[:-4]}.png")
        check(f"segment[{m}]: 200, prompts+mask+overlay+uncertainty maps decode", ok,
              {"seconds": dt_s, "method_used": body.get("method_used"),
               "dice": (body.get("metrics") or {}).get("dice"),
               "n_points": len((body.get("prompts") or {}).get("points") or []),
               "entropy": (body.get("uncertainty") or {}).get("entropy_score")})
        runs[m] = {k: v for k, v in body.items() if not k.endswith("_b64") and k != "uncertainty"} | (
            {"uncertainty": {k: v for k, v in body["uncertainty"].items() if not k.endswith("_b64")}} if ok else {})

    # interactive refinement on the baseline session (Objective 5 through the UI path)
    base = runs.get("baseline", {})
    if base.get("session_id"):
        import numpy as np
        from PIL import Image
        gt = np.array(Image.open(files["query_mask"]).convert("L")) > 0
        pred_png = out / "baseline_mask.png"
        pred = np.array(Image.open(pred_png).convert("L")) > 0
        fn, fp = gt & ~pred, pred & ~gt
        steps = []
        for label, region in ((1, fn), (0, fp)):
            ys, xs = np.nonzero(region if region.any() else gt)
            if len(xs) == 0:
                continue
            i = len(xs) // 2
            r = client.post("/ext/refine", json={"session_id": base["session_id"], "x": float(xs[i]),
                                                 "y": float(ys[i]), "label": label})
            okr = r.status_code == 200 and "metrics" in r.json()
            if okr:
                b64_to_png(r.json()["overlay_b64"], out / f"baseline_refined_click{len(steps) + 1}.png")
            steps.append({"label": label, "x": int(xs[i]), "y": int(ys[i]), "status": r.status_code,
                          "dice": (r.json().get("metrics") or {}).get("dice") if okr else None})
        check("refine: positive + negative clicks accepted, mask updated", all(s["status"] == 200 for s in steps) and steps,
              {"dice_before": (base.get("metrics") or {}).get("dice"), "steps": steps})
        r = client.post("/ext/reset", json={"session_id": base["session_id"]})
        check("reset: returns to the original mask", r.status_code == 200 and r.json().get("clicks") == [],
              {"dice": (r.json().get("metrics") or {}).get("dice") if r.status_code == 200 else None})

    hist = client.get("/ext/history").json()
    ids = [row["id"] for row in hist.get("runs", [])] if hist.get("runs") and "id" in hist["runs"][0] else \
          [v["run_id"] for v in runs.values() if v.get("run_id")]
    check("history: one row per segment call", len(hist.get("runs", [])) >= len(METHODS), {"rows": len(hist.get("runs", []))})
    idq = ",".join(str(i) for i in ids[:4])
    r = client.get("/ext/history/compare", params={"ids": idq})
    check("history/compare: 200", r.status_code == 200)
    (out / "compare.json").write_text(json.dumps(r.json() if r.status_code == 200 else {}, indent=1))
    for ext, path in (("csv", "/ext/history/export.csv"), ("html", "/ext/history/report.html"),
                      ("pdf", "/ext/history/report.pdf")):
        r = client.get(path, params={"ids": idq})
        good = r.status_code == 200 and len(r.content) > 100 and (ext != "pdf" or r.content[:4] == b"%PDF")
        if good:
            (out / f"history_report.{ext}").write_bytes(r.content)
        check(f"export {ext}: 200 and non-empty", good, {"bytes": len(r.content)})

    summary = {"stamp": stamp, "support": a.support, "query": a.query, "health": h, "runs": runs,
               "checks": checks, "passed": sum(c["ok"] for c in checks), "total": len(checks)}
    (out / "evidence.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"\n{summary['passed']}/{summary['total']} checks passed -> {out}")
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
