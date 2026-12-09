#!/usr/bin/env python
"""
Clean and prepare FaceForensics++ (c23) for training a CNN + GRU model.

Instead of single spread-out frames, every sample is a CLIP: seq_len frames taken
at a fixed stride from one stretch of a video, with one smooth, tracked face box
per clip so the crop does not jitter from frame to frame.

Step 1: extract
    - builds a label table from the official split files (pairs of original IDs)
    - picks evenly spaced clip start points in every video (more clips from real
      than fake)
    - detects + tracks the face across the clip, interpolates short detection gaps,
      smooths the box, crops with a margin, resizes
    - drops a WHOLE clip if it has too many missing faces / multiple faces /
      a small face / blur, and logs every drop
    - saves crops (one folder per clip) + one meta.json per video (resumable)

Step 2: balance
    - within each split, makes real and fake clip counts equal, and the four
      fake methods equal inside the fake class
    - writes clips_balanced.csv (the file your Dataset class should read)

Dataset hint: each row's `dir` is a folder holding seq_len images named in frame
order, so  sorted(Path(root, row.dir).glob("*.png"))  gives the sequence.

Usage:
    python prepare_data.py extract --root ff --splits splits --out data --limit_pairs 3
    python prepare_data.py extract --root ff --splits splits --out data
    python prepare_data.py balance --out data

Use a fresh --out if you change clip settings (resume only checks meta.json exists).

    python prepare_data.py extract --root ff --splits splits --out data --limit_pairs 3


Requires: pip install opencv-python numpy tqdm
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

FAKE_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
SPLITS = ["train", "val", "test"]
COMPRESSION = "c23"
DETECT_MAX_SIDE = 640  # detect on a downscaled copy for speed
DROP_REASONS = ["read_error", "no_face", "multi_face", "small_face", "blurry"]
CLIP_COLS = ["dir", "video", "label", "method", "split", "start", "stride",
             "n_frames", "face_px", "blur", "interpolated"]


# --------------------------------------------------------------------------
# Step 1a: label table from the official splits
# --------------------------------------------------------------------------
def norm_id(x):
    return f"{x:03d}" if isinstance(x, int) else str(x)


def load_pairs(splits_dir, limit_pairs=None):
    pairs = {}
    for s in SPLITS:
        path = Path(splits_dir) / f"{s}.json"
        data = json.load(open(path))
        out = []
        for entry in data:
            if len(entry) != 2:
                raise ValueError(f"{path}: expected [id_a, id_b] pairs, got {entry!r}")
            out.append((norm_id(entry[0]), norm_id(entry[1])))
        pairs[s] = out[:limit_pairs] if limit_pairs else out
    return pairs


def build_table(root, pairs):
    root = Path(root)
    rows = []
    for split, plist in pairs.items():
        for a, b in plist:
            for v in (a, b):
                rows.append(dict(
                    video=v, label=0, method="original", split=split,
                    path=str(root / "original_sequences" / "youtube" / COMPRESSION / "videos" / f"{v}.mp4")))
            for m in FAKE_METHODS:
                for v in (f"{a}_{b}", f"{b}_{a}"):
                    rows.append(dict(
                        video=v, label=1, method=m, split=split,
                        path=str(root / "manipulated_sequences" / m / COMPRESSION / "videos" / f"{v}.mp4")))
    return rows


def check_no_leakage(rows):
    """Every original ID must live in exactly one split, and every fake must be in
    the same split as both of its source IDs."""
    id_split = {}
    for r in rows:
        if r["label"] == 0:
            if r["video"] in id_split and id_split[r["video"]] != r["split"]:
                raise AssertionError(f"original {r['video']} appears in two splits")
            id_split[r["video"]] = r["split"]
    for r in rows:
        if r["label"] == 1:
            a, b = r["video"].split("_")
            if id_split[a] != r["split"] or id_split[b] != r["split"]:
                raise AssertionError(f"fake {r['video']} is in a different split than its sources")


# --------------------------------------------------------------------------
# Step 1b: per-video processing (runs in worker processes)
# --------------------------------------------------------------------------
_DET = None
_DET_KIND = None


def init_worker(yunet_model):
    global _DET, _DET_KIND
    cv2.setNumThreads(1)
    if yunet_model:
        _DET = cv2.FaceDetectorYN.create(yunet_model, "", (320, 320), 0.8, 0.3, 5000)
        _DET_KIND = "yunet"
    else:
        _DET = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if _DET.empty():
            raise RuntimeError("Could not load the Haar cascade from your OpenCV install. "
                               "Run: pip install opencv-python  (not the -headless build), "
                               "or pass --yunet_model path/to/face_detection_yunet_2023mar.onnx")
        _DET_KIND = "haar"


def detect_faces(frame):
    """Returns a list of (x, y, w, h) boxes in original-frame coordinates."""
    h, w = frame.shape[:2]
    ds = min(1.0, DETECT_MAX_SIDE / max(h, w))
    small = cv2.resize(frame, (int(w * ds), int(h * ds))) if ds < 1.0 else frame
    if _DET_KIND == "yunet":
        _DET.setInputSize((small.shape[1], small.shape[0]))
        _, faces = _DET.detect(small)
        boxes = [] if faces is None else [tuple(f[:4]) for f in faces]
    else:
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        boxes = _DET.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        boxes = [tuple(b) for b in boxes]
    return [tuple(float(v) / ds for v in b) for b in boxes]


def face_crop(frame, box, scale, size):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    side = max(8, int(round(max(w, h) * scale)))
    padded = cv2.copyMakeBorder(frame, side, side, side, side, cv2.BORDER_CONSTANT, value=0)
    x0 = max(0, int(round(cx - side / 2)) + side)
    y0 = max(0, int(round(cy - side / 2)) + side)
    crop = padded[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


# ---- clip-level helpers ----------------------------------------------------
def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def track_boxes(dets, min_iou=0.2):
    """One box per frame (or None). Starts from the largest face, then follows the
    detection that overlaps most with the previous box. A detection that overlaps
    < min_iou with the track is treated as a different person -> frame is 'missing'."""
    out, prev = [], None
    for d in dets:
        if not d:
            out.append(None)
            continue
        if prev is None:
            box = max(d, key=lambda b: b[2] * b[3])
        else:
            box = max(d, key=lambda b: iou(prev, b))
            if iou(prev, box) < min_iou:
                out.append(None)
                continue
        out.append(box)
        prev = box
    return out


def fill_and_smooth(boxes, k):
    """Linearly interpolate missing boxes, then moving-average each coordinate."""
    idx = np.arange(len(boxes))
    ok = np.array([b is not None for b in boxes])
    arr = np.array([b if b is not None else (0, 0, 0, 0) for b in boxes], dtype=np.float64)
    for j in range(4):
        arr[:, j] = np.interp(idx, idx[ok], arr[ok, j])
    k = k if k % 2 else k + 1
    if k > 1:
        pad = k // 2
        p = np.pad(arr, ((pad, pad), (0, 0)), mode="edge")
        ker = np.ones(k) / k
        arr = np.stack([np.convolve(p[:, j], ker, mode="valid") for j in range(4)], axis=1)
    return arr


def build_clip(frames, task):
    """frames: seq_len BGR frames in order. Returns (crops, info) or (None, drop_reason)."""
    dets = [detect_faces(f) for f in frames]
    if task["drop_multi"] and any(len(d) > 1 for d in dets):
        return None, "multi_face"

    boxes = track_boxes(dets)
    n_missing = sum(b is None for b in boxes)
    if n_missing > task["max_missing"] or n_missing == len(boxes):
        return None, "no_face"

    sm = fill_and_smooth(boxes, task["smooth"])
    face_px = float(np.min(sm[:, 2:4]))
    if face_px < task["min_face"]:
        return None, "small_face"

    crops = [face_crop(f, tuple(b), task["scale"], task["size"]) for f, b in zip(frames, sm)]
    blur = float(np.median([cv2.Laplacian(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                            for c in crops]))
    if blur < task["blur_thresh"]:
        return None, "blurry"
    return crops, dict(face_px=int(face_px), blur=round(blur, 1), interpolated=n_missing)


def clip_starts(total, span, n_clips):
    last = total - span
    if last < 0:
        return []
    return sorted(set(np.linspace(0, last, n_clips).astype(int).tolist()))


def process_video(task):
    out_root = Path(task["out"])
    rel_dir = Path("crops") / task["split"] / task["method"] / task["video"]
    out_dir = out_root / rel_dir
    meta_path = out_dir / "meta.json"
    if meta_path.exists():  # resume support
        return json.load(open(meta_path))
    out_dir.mkdir(parents=True, exist_ok=True)

    L, stride, n_want = task["seq_len"], task["stride"], task["n_clips"]
    span = (L - 1) * stride + 1
    drops = Counter()
    kept = []
    cap = cv2.VideoCapture(task["path"])
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    starts = clip_starts(total, span, n_want) if total > 0 else []

    if not starts:  # unreadable or shorter than one clip
        sampled = n_want
        drops["read_error"] += n_want
    else:
        sampled = len(starts)
        clips = [(ci, s, [s + k * stride for k in range(L)]) for ci, s in enumerate(starts)]
        need = {i for _, _, ids in clips for i in ids}
        last = max(need)
        buf, pending, i = {}, list(clips), 0
        failed_read = set()

        def finish_clip(ci, s, ids):
            if any(j in failed_read or j not in buf for j in ids):
                drops["read_error"] += 1
                return
            crops, info = build_clip([buf[j] for j in ids], task)
            if crops is None:
                drops[info] += 1
                return
            clip_rel = rel_dir / f"c{ci:02d}"
            (out_root / clip_rel).mkdir(parents=True, exist_ok=True)
            params = [cv2.IMWRITE_JPEG_QUALITY, 95] if task["ext"] == "jpg" else []
            for j, c in zip(ids, crops):
                cv2.imwrite(str(out_root / clip_rel / f"{task['video']}_c{ci:02d}_f{j:05d}.{task['ext']}"),
                            c, params)
            kept.append(dict(dir=clip_rel.as_posix(), start=s, stride=stride, n_frames=L, **info))

        while i <= last and pending:
            if not cap.grab():
                break
            if i in need:
                ok, frame = cap.retrieve()
                if ok:
                    buf[i] = frame
                else:
                    failed_read.add(i)
            # process every clip whose last frame has just been read
            while pending and pending[0][2][-1] == i:
                finish_clip(*pending.pop(0))
                nxt = min((ids[0] for _, _, ids in pending), default=None)
                for j in [j for j in buf if nxt is None or j < nxt]:
                    del buf[j]
            i += 1
        # video ended early: remaining clips could not be read
        drops["read_error"] += len(pending)
    cap.release()

    meta = dict(video=task["video"], split=task["split"], method=task["method"], label=task["label"],
                sampled=sampled, kept=kept, drops=dict(drops))
    json.dump(meta, open(meta_path, "w"))
    return meta


# --------------------------------------------------------------------------
# Step 1: extract
# --------------------------------------------------------------------------
def cmd_extract(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = build_table(a.root, load_pairs(a.splits, a.limit_pairs))
    check_no_leakage(rows)
    print("Leakage check passed: every original ID is in one split and every fake "
          "shares a split with both of its sources.")
    span = (a.seq_len - 1) * a.stride + 1
    print(f"Clips: {a.seq_len} frames, stride {a.stride} -> each clip spans {span} video frames "
          f"(~{span / 30:.1f}s at 30 fps).")

    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "label", "method", "split", "path"])
        w.writeheader()
        w.writerows(rows)

    tasks, missing = [], Counter()
    for r in rows:
        if not Path(r["path"]).exists():
            missing[(r["split"], r["method"])] += 1
            continue
        tasks.append(dict(r, out=str(out), ext=a.ext, size=a.size, scale=a.scale,
                          min_face=a.min_face, blur_thresh=a.blur_thresh, drop_multi=a.drop_multi,
                          seq_len=a.seq_len, stride=a.stride, max_missing=a.max_missing, smooth=a.smooth,
                          n_clips=a.real_clips if r["label"] == 0 else a.fake_clips))
    print(f"{len(rows)} videos in label table, {len(tasks)} found on disk, "
          f"{sum(missing.values())} missing")
    if missing:
        print("Missing by (split, method):", dict(missing))

    det = "YuNet" if a.yunet_model else "Haar cascade"
    print(f"Face detector: {det}. Processing with {a.workers} workers...")
    metas = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker,
                             initargs=(a.yunet_model,)) as pool:
        for m in tqdm(pool.map(process_video, tasks, chunksize=4), total=len(tasks)):
            metas.append(m)

    # clips.csv (every kept clip) and a summary of what was dropped
    stats = defaultdict(lambda: dict(videos=0, sampled=0, kept=0, **{r: 0 for r in DROP_REASONS}))
    with open(out / "clips.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CLIP_COLS)
        w.writeheader()
        for m in metas:
            s = stats[(m["split"], m["method"])]
            s["videos"] += 1
            s["sampled"] += m["sampled"]
            s["kept"] += len(m["kept"])
            for reason, n in m["drops"].items():
                s[reason] += n
            for k in m["kept"]:
                w.writerow(dict(k, video=m["video"], label=m["label"], method=m["method"], split=m["split"]))

    cols = ["split", "method", "videos", "sampled", "kept"] + DROP_REASONS
    with open(out / "summary_extract.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for (split, method), s in sorted(stats.items()):
            w.writerow([split, method] + [s[c] for c in cols[2:]])
    print("\n(sampled / kept / drops are counted in CLIPS)")
    print("  ".join(f"{c:>12}" for c in cols))
    for (split, method), s in sorted(stats.items()):
        print("  ".join(f"{v:>12}" for v in [split, method] + [s[c] for c in cols[2:]]))
    print(f"\nWrote {out / 'clips.csv'} and {out / 'summary_extract.csv'}. "
          f"Look at the numbers above before balancing: a method or class that lost "
          f"far more clips than the others means a bias to investigate.")


# --------------------------------------------------------------------------
# Step 2: balance
# --------------------------------------------------------------------------
def cmd_balance(a):
    out = Path(a.out)
    rng = random.Random(a.seed)
    rows = list(csv.DictReader(open(out / "clips.csv")))
    by = defaultdict(list)
    for r in rows:
        by[(r["split"], r["method"])].append(r)

    selected = []
    print(f"{'split':>6} {'real_before':>12} {'fake_before':>12} {'per_method':>11} {'real_after':>11} {'fake_after':>11}")
    for split in SPLITS:
        real = by.get((split, "original"), [])
        fake = {m: by.get((split, m), []) for m in FAKE_METHODS if by.get((split, m))}
        if not real or not fake:
            print(f"{split:>6}: skipped (real={len(real)}, fake methods={len(fake)})")
            continue
        n_methods = len(fake)
        per_method = min(min(len(v) for v in fake.values()), len(real) // n_methods)
        picks = []
        for m in fake:
            picks += rng.sample(fake[m], per_method)
        picks += rng.sample(real, per_method * n_methods)
        selected += picks
        print(f"{split:>6} {len(real):>12} {sum(len(v) for v in fake.values()):>12} "
              f"{per_method:>11} {per_method * n_methods:>11} {per_method * n_methods:>11}")

    with open(out / "clips_balanced.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(selected)
    print(f"\nWrote {out / 'clips_balanced.csv'} ({len(selected)} clips, seed {a.seed}). "
          f"Read this file in your Dataset class, not clips.csv.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="sample clips, track + crop faces, filter")
    e.add_argument("--root", required=True, help="folder containing original_sequences/ and manipulated_sequences/")
    e.add_argument("--splits", required=True, help="folder with train.json, val.json, test.json")
    e.add_argument("--out", default="data")
    e.add_argument("--seq_len", type=int, default=16, help="frames per clip")
    e.add_argument("--stride", type=int, default=2, help="video-frame step between clip frames (1 = consecutive)")
    e.add_argument("--real_clips", type=int, default=4, help="clips sampled per real video")
    e.add_argument("--fake_clips", type=int, default=1, help="clips sampled per fake video")
    e.add_argument("--max_missing", type=int, default=2,
                   help="max frames per clip with no tracked face (interpolated); more -> clip dropped")
    e.add_argument("--smooth", type=int, default=5, help="moving-average window for the crop box (1 = off)")
    e.add_argument("--size", type=int, default=224, help="output crop size in pixels")
    e.add_argument("--scale", type=float, default=1.3, help="crop side = scale x face box size")
    e.add_argument("--min_face", type=int, default=64, help="drop clips with faces smaller than this many pixels")
    e.add_argument("--blur_thresh", type=float, default=20.0,
                   help="drop clips whose median crop Laplacian variance is below this")
    e.add_argument("--drop_multi", action="store_true", help="drop clips with more than one detected face in any frame")
    e.add_argument("--ext", choices=["png", "jpg"], default="png")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--limit_pairs", type=int, default=None, help="only use the first N pairs per split (for testing)")
    e.add_argument("--yunet_model", default=None, help="path to YuNet .onnx file (default: Haar cascade)")
    e.set_defaults(func=cmd_extract)

    b = sub.add_parser("balance", help="equalize real/fake and per-method clip counts in each split")
    b.add_argument("--out", default="data")
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(func=cmd_balance)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
