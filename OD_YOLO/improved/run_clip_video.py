import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

from run_yolo_clip import ClipVerifier, REFINED_PROMPTS, MODEL, REVISION, crop_candidate, draw, read_csv, write_csv, cv2, np, torch
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_full"
BASE = ROOT.parent / "baseline"
BATCH = 32
BLOCK = 1500
CACHE_SIZE = 18000


def batches(captures, indices):
    for start in range(0, len(indices), BLOCK):
        yield start, indices[start:start + BLOCK], captures


def render_block(verifier, cache, capture, ids, candidates, out, width, height, fps, ffmpeg):
    temp = out / "video.partial.mp4"
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
               "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-threads", "2",
               "-pix_fmt", "yuv420p", str(temp)]
    scores, counts = [], []
    pending, pending_frames = {}, []

    def flush(encoder):
        keys = list(pending)
        if keys:
            for key, values in zip(keys, verifier.score([pending[k] for k in keys]), strict=True):
                cache[key] = values
        for frame, image, boxes in pending_frames:
            kept = []
            for row, key in boxes:
                person, chair, coat = cache[key]
                keep = chair - person < 0.01 and coat - person < 0.05
                scores.append(dict(row, clip_person=person, clip_chair=chair, clip_coat=coat, clip_keep=keep))
                if keep:
                    kept.append(row)
            counts.append({"frame_index": frame, "person_count": len(kept)})
            encoder.stdin.write(draw(image, kept, "YOLO26 0.35 + CLIP").tobytes())
        pending.clear()
        pending_frames.clear()
        while len(cache) > CACHE_SIZE:
            cache.popitem(last=False)

    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for frame in ids:
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot decode source frame {frame}")
                boxes = []
                for row in candidates.get(frame, ()):
                    crop = crop_candidate(image, row)
                    key = (crop.size, hashlib.sha256(crop.tobytes()).digest())
                    if key in cache:
                        cache.move_to_end(key)
                    elif key not in pending:
                        pending[key] = crop
                    boxes.append((row, key))
                pending_frames.append((frame, image, boxes))
                if len(pending) >= BATCH or len(pending_frames) >= 64:
                    flush(encoder)
            flush(encoder)
        finally:
            encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Video encoder failed")
    fields = ["frame_index", "time_s", "x1", "y1", "x2", "y2", "confidence",
              "clip_person", "clip_chair", "clip_coat", "clip_keep"]
    write_csv(out / "scores.csv", scores, fields)
    write_csv(out / "counts.csv", counts, ["frame_index", "person_count"])
    temp.replace(out / "video.mp4")


def video_info(path, expected, fps):
    capture = cv2.VideoCapture(str(path))
    try:
        if (int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != expected
                or abs(capture.get(cv2.CAP_PROP_FPS) - fps) > 0.01 or not capture.read()[0]):
            raise RuntimeError(f"Video validation failed: {path}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, expected - 1)
        if not capture.read()[0]:
            raise RuntimeError(f"Cannot read final frame: {path}")
    finally:
        capture.release()


def main():
    OUT.mkdir(exist_ok=True)
    blocks = OUT / "blocks"
    blocks.mkdir(exist_ok=True)
    src = BASE / "results"
    meta = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    frames = read_csv(src / "frame_counts.csv")
    valid = [int(row["frame_index"]) for row in frames if row["status"] == "processed"]
    recovery = BASE / "recovery_work"
    assert valid == json.loads((recovery / "source_indices.json").read_text())
    prefix = meta["direct_opencv_prefix_frames"]
    assert valid[:prefix] == list(range(prefix))
    candidates = defaultdict(list)
    control = ROOT.parent / "conf_035" / "results" / "detections.csv"
    for row in read_csv(control):
        candidates[int(row["frame_index"])].append(row)

    input_video = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(meta["source"])
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    width, height = meta["resolution"]
    fps = meta["source_fps"]
    verifier = ClipVerifier(REFINED_PROMPTS)
    cache = OrderedDict()
    paths = []
    done = 0
    started = time.perf_counter()
    for segment, (video, frame_ids) in enumerate(((input_video, valid[:prefix]),
                                                  (recovery / "decoded.mkv", valid[prefix:]))):
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open {video}")
        try:
            for start, ids, _ in batches(capture, frame_ids):
                block = blocks / f"{segment}_{start:05d}"
                block.mkdir(exist_ok=True)
                paths.append(block)
                if not (block / "video.mp4").exists():
                    current = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
                    if current != start and not capture.set(cv2.CAP_PROP_POS_FRAMES, start):
                        raise RuntimeError(f"Cannot position decoder at {start}")
                    render_block(verifier, cache, capture, ids, candidates, block, width, height, fps, ffmpeg)
                done += len(ids)
                print(f"{done:,}/{len(valid):,} frames | {time.perf_counter() - started:.0f}s", flush=True)
        finally:
            capture.release()
    all_scores = [row for path in paths for row in read_csv(path / "scores.csv")]
    all_counts = [row for path in paths for row in read_csv(path / "counts.csv")]
    assert [int(row["frame_index"]) for row in all_counts] == valid
    assert len(all_scores) == sum(map(len, candidates.values()))
    kept = [row for row in all_scores if row["clip_keep"] == "True"]
    counts = {row["frame_index"]: row["person_count"] for row in all_counts}
    for row in frames:
        if row["status"] == "processed":
            row["person_count"] = counts[row["frame_index"]]
    assert sum(map(int, counts.values())) == len(kept)
    write_csv(OUT / "candidate_scores.csv", all_scores, list(all_scores[0]))
    write_csv(OUT / "detections.csv", kept, list(all_scores[0]))
    write_csv(OUT / "frame_counts.csv", frames, list(frames[0]))
    listing = OUT / "segments.txt"
    listing.write_text("".join(f"file 'blocks/{path.name}/video.mp4'\n" for path in paths), encoding="ascii")
    temp = OUT / "detections.partial.mp4"
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
                    "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(temp)], check=True)
    video_info(temp, len(valid), fps)
    temp.replace(OUT / "detections.mp4")
    (OUT / "summary.json").write_text(json.dumps({
        "source_sha256": meta["source_sha256"], "clip_model": MODEL, "clip_revision": REVISION,
        "prompts": REFINED_PROMPTS, "yolo_conf": 0.35, "chair_margin": 0.01, "coat_margin": 0.05,
        "frames": len(valid), "fps": fps, "resolution": [width, height],
        "yolo_candidates": len(all_scores), "kept": len(kept), "clip_rejected": len(all_scores) - len(kept),
        "decode_failed_frame_indices": meta["decode_failed_frame_indices"],
    }, indent=2), encoding="utf-8")
    print("Verified:", OUT / "detections.mp4", flush=True)


if __name__ == "__main__":
    main()
