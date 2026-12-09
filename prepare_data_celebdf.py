#!/usr/bin/env python
"""
Extract face-crop clips from the Celeb-DF (v2) OFFICIAL TEST LIST, using exactly the
same clip sampling, face tracking, cropping and filtering as prepare_data_gru.py
(so the crops match the FF++ training data for a fair cross-dataset test).

Put this file in the same folder as prepare_data_gru.py (it imports from it).

Step 1: extract
    - reads List_of_testing_videos.txt (lines like "1 YouTube-real/00170.mp4",
      first column 1 = real, 0 = fake)
    - label is taken from the folder (Celeb-real / YouTube-real = 0,
      Celeb-synthesis = 1) and checked against the first column
    - samples clips per video, tracks + crops faces, drops bad clips (same code
      as the FF++ script), writes clips.csv + summary_extract.csv

Step 2: balance
    - subsamples so real and fake clip counts are equal -> clips_balanced.csv
    - skip this step if you want to evaluate on the full unbalanced set
      (then read clips.csv and report AUC as well as accuracy)

Usage:
    python prepare_data_celebdf.py extract --root Celeb-DF-v2 --out data_celebdf --limit 10
    python prepare_data_celebdf.py extract --root Celeb-DF-v2 --out data_celebdf
    python prepare_data_celebdf.py balance --out data_celebdf

Use a fresh --out (resume only checks that meta.json exists).
Clip settings must match the ones used for FF++: seq_len 16, stride 2, scale 1.3,
size 224, same detector (Haar unless you passed --yunet_model for FF++ too).
"""
import argparse
import csv
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tqdm import tqdm

from prepare_data_gru import CLIP_COLS, DROP_REASONS, init_worker, process_video

REAL_DIRS = {"Celeb-real", "YouTube-real"}
FAKE_DIRS = {"Celeb-synthesis"}
SPLIT = "test"

import csv
rows = list(csv.DictReader(open("data_celebdf_noblur/clips.csv")))
for lab in ("0", "1"):
    b = sorted(float(r["blur"]) for r in rows if r["label"] == lab)
    print("real" if lab == "0" else "fake", len(b), b[:3], b[len(b)//2], b[-1])

def load_test_list(root, list_path):
    """Returns one row per listed video. Label comes from the folder name."""
    root = Path(root)
    rows, mismatch, seen = [], 0, set()
    with open(list_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 2 or not parts[0].isdigit():
                continue  # blank line or header
            flag, rel = int(parts[0]), parts[1].replace("\\", "/")
            folder = rel.split("/")[0]
            if folder in REAL_DIRS:
                label = 0
            elif folder in FAKE_DIRS:
                label = 1
            else:
                raise ValueError(f"Unexpected folder in list: {rel!r}")
            if flag != 1 - label:  # list says 1 = real, 0 = fake
                mismatch += 1
            key = (folder, Path(rel).stem)
            if key in seen:
                continue
            seen.add(key)
            rows.append(dict(video=Path(rel).stem, label=label, method=folder,
                             split=SPLIT, path=str(root / rel)))
    if mismatch:
        print(f"WARNING: {mismatch} lines where the list's first column disagrees "
              f"with the folder name. Labels follow the folder name.")
    return rows


def cmd_extract(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    list_path = a.test_list or Path(a.root) / "List_of_testing_videos.txt"
    rows = load_test_list(a.root, list_path)
    if a.limit:
        # keep both classes when testing on a few videos
        real = [r for r in rows if r["label"] == 0][:a.limit]
        fake = [r for r in rows if r["label"] == 1][:a.limit]
        rows = real + fake

    n_real = sum(r["label"] == 0 for r in rows)
    print(f"{len(rows)} videos in test list: {n_real} real, {len(rows) - n_real} fake")
    span = (a.seq_len - 1) * a.stride + 1
    print(f"Clips: {a.seq_len} frames, stride {a.stride} -> each clip spans {span} video frames.")

    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "label", "method", "split", "path"])
        w.writeheader()
        w.writerows(rows)

    tasks, missing = [], 0
    for r in rows:
        if not Path(r["path"]).exists():
            missing += 1
            continue
        tasks.append(dict(r, out=str(out), ext=a.ext, size=a.size, scale=a.scale,
                          min_face=a.min_face, blur_thresh=a.blur_thresh,
                          drop_multi=a.drop_multi, seq_len=a.seq_len, stride=a.stride,
                          max_missing=a.max_missing, smooth=a.smooth,
                          n_clips=a.real_clips if r["label"] == 0 else a.fake_clips))
    print(f"{len(tasks)} found on disk, {missing} missing")
    if missing:
        print("Missing videos: check --root points at the folder containing "
              "Celeb-real/, YouTube-real/ and Celeb-synthesis/.")
    if not tasks:
        return

    det = "YuNet" if a.yunet_model else "Haar cascade"
    print(f"Face detector: {det}. Processing with {a.workers} workers...")
    metas = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker,
                             initargs=(a.yunet_model,)) as pool:
        for m in tqdm(pool.map(process_video, tasks, chunksize=4), total=len(tasks)):
            metas.append(m)

    stats = defaultdict(lambda: dict(videos=0, sampled=0, kept=0, **{r: 0 for r in DROP_REASONS}))
    with open(out / "clips.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CLIP_COLS)
        w.writeheader()
        for m in metas:
            s = stats[m["method"]]
            s["videos"] += 1
            s["sampled"] += m["sampled"]
            s["kept"] += len(m["kept"])
            for reason, n in m["drops"].items():
                s[reason] += n
            for k in m["kept"]:
                w.writerow(dict(k, video=m["video"], label=m["label"],
                                method=m["method"], split=m["split"]))

    cols = ["method", "videos", "sampled", "kept"] + DROP_REASONS
    with open(out / "summary_extract.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for method, s in sorted(stats.items()):
            w.writerow([method] + [s[c] for c in cols[1:]])
    print("\n(sampled / kept / drops are counted in CLIPS)")
    print("  ".join(f"{c:>15}" for c in cols))
    for method, s in sorted(stats.items()):
        print("  ".join(f"{v:>15}" for v in [method] + [s[c] for c in cols[1:]]))
    print(f"\nWrote {out / 'clips.csv'} and {out / 'summary_extract.csv'}.")


def cmd_balance(a):
    out = Path(a.out)
    rng = random.Random(a.seed)
    rows = list(csv.DictReader(open(out / "clips.csv")))
    real = [r for r in rows if r["label"] == "0"]
    fake = [r for r in rows if r["label"] == "1"]
    n = min(len(real), len(fake))
    picks = rng.sample(real, n) + rng.sample(fake, n)
    with open(out / "clips_balanced.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(picks)
    print(f"real {len(real)} -> {n}, fake {len(fake)} -> {n}. "
          f"Wrote {out / 'clips_balanced.csv'} ({len(picks)} clips, seed {a.seed}).")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="sample clips from the Celeb-DF test list")
    e.add_argument("--root", required=True,
                   help="Celeb-DF folder containing Celeb-real/, YouTube-real/, Celeb-synthesis/")
    e.add_argument("--test_list", default=None,
                   help="path to List_of_testing_videos.txt (default: <root>/List_of_testing_videos.txt)")
    e.add_argument("--out", default="data_celebdf")
    e.add_argument("--seq_len", type=int, default=16)
    e.add_argument("--stride", type=int, default=2)
    e.add_argument("--real_clips", type=int, default=8, help="clips per real video")
    e.add_argument("--fake_clips", type=int, default=4, help="clips per fake video")
    e.add_argument("--max_missing", type=int, default=2)
    e.add_argument("--smooth", type=int, default=5)
    e.add_argument("--size", type=int, default=224)
    e.add_argument("--scale", type=float, default=1.3)
    e.add_argument("--min_face", type=int, default=64)
    e.add_argument("--blur_thresh", type=float, default=20.0)
    e.add_argument("--drop_multi", action="store_true")
    e.add_argument("--ext", choices=["png", "jpg"], default="jpg")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--limit", type=int, default=None,
                   help="only the first N real and N fake videos (for testing)")
    e.add_argument("--yunet_model", default=None)
    e.set_defaults(func=cmd_extract)

    b = sub.add_parser("balance", help="equalize real and fake clip counts")
    b.add_argument("--out", default="data_celebdf")
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(func=cmd_balance)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
