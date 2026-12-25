#!/usr/bin/env python3
"""Download the Medical Segmentation Decathlon (MSD) CT datasets used in this project.

Usage (run from the project root):
    python download_data.py spleen                  # main (finalized) pipeline, ~1.5 GB
    python download_data.py liver pancreas lung     # exploratory organs
    python download_data.py all

Each dataset is saved as data/TaskXX_Name/ with imagesTr/, labelsTr/ and dataset.json,
which is the layout evaluate_organ.py and the spleen pipeline expect.
Interrupted downloads resume where they stopped when you run the command again.
Source: Medical Segmentation Decathlon (http://medicaldecathlon.com), CC-BY-SA 4.0,
via the public MONAI mirror below.
"""
import argparse
import os
import sys
import tarfile
import urllib.error
import urllib.request

BASE = "https://msd-for-monai.s3-us-west-2.amazonaws.com/"
TASKS = {
    "spleen":   ("Task09_Spleen",   "~1.5 GB", "label 1 = spleen"),
    "liver":    ("Task03_Liver",    "~29 GB",  "label 1 = liver, 2 = liver tumour"),
    "pancreas": ("Task07_Pancreas", "~12 GB",  "label 1 = pancreas, 2 = pancreas tumour"),
    "lung":     ("Task06_Lung",     "~8.5 GB", "label 1 = lung TUMOUR (not the whole lung)"),
}


def download(url, dest):
    done = os.path.getsize(dest) if os.path.exists(dest) else 0
    headers = {"Range": f"bytes={done}-"} if done else {}
    try:
        resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers))
    except urllib.error.HTTPError as e:
        if e.code == 416:  # already fully downloaded
            print("  archive already complete")
            return
        raise
    with resp:
        if done and resp.status != 206:  # server ignored the resume request
            done = 0
        total = done + int(resp.headers.get("Content-Length", 0))
        with open(dest, "ab" if done else "wb") as f:
            while True:
                chunk = resp.read(8 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                print(f"\r  downloaded {done / 1e9:6.2f} / {total / 1e9:.2f} GB", end="", flush=True)
    print()


def extract(tar_path, out_dir):
    print("  unpacking (training images and labels only) ...")
    kw = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    with tarfile.open(tar_path) as t:
        members = [
            m for m in t
            if not os.path.basename(m.name).startswith("._")  # macOS metadata files in MSD archives
            and "/imagesTs/" not in m.name                     # test images have no labels; not used
        ]
        t.extractall(out_dir, members=members, **kw)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tasks", nargs="+", choices=list(TASKS) + ["all"])
    p.add_argument("--data_dir", default="data")
    p.add_argument("--keep_tar", action="store_true", help="keep the .tar after unpacking")
    args = p.parse_args()

    names = list(TASKS) if "all" in args.tasks else args.tasks
    os.makedirs(args.data_dir, exist_ok=True)

    for name in names:
        task, size, labels = TASKS[name]
        root = os.path.join(args.data_dir, task)
        print(f"\n== {name}: {task} ({size}) | {labels}")
        if os.path.isdir(os.path.join(root, "labelsTr")):
            print("  already present, skipping")
        else:
            tar_path = os.path.join(args.data_dir, task + ".tar")
            download(BASE + task + ".tar", tar_path)
            extract(tar_path, args.data_dir)
            if not args.keep_tar:
                os.remove(tar_path)
        n_img = len([f for f in os.listdir(os.path.join(root, "imagesTr")) if not f.startswith(".")])
        n_lbl = len([f for f in os.listdir(os.path.join(root, "labelsTr")) if not f.startswith(".")])
        print(f"  {root}: {n_img} images, {n_lbl} labels")
        if n_img != n_lbl:
            print("  WARNING: image and label counts differ", file=sys.stderr)


if __name__ == "__main__":
    main()
