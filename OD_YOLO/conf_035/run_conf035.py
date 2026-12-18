import csv
import json
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "baseline"
SOURCE_RESULTS = BASE / "results"
THRESHOLD = 0.35
CASES = {3793: "chair", 51777: "coat", 53676: "coat_and_chair"}
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "ultralytics_config")
os.environ["YOLO_OFFLINE"] = "true"
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coordinates(row):
    return [float(row[key]) for key in ("x1", "y1", "x2", "y2", "confidence")]


def annotated(image, boxes):
    annotator = Annotator(image.copy(), line_width=2)
    for *box, confidence in reversed(boxes):
        annotator.box_label(box, f"person {confidence:.2f}", color=colors(0, True))
    return annotator.result()


def main():
    baseline = json.loads((SOURCE_RESULTS / "summary.json").read_text(encoding="utf-8"))
    frames = read_csv(SOURCE_RESULTS / "frame_counts.csv")
    detections = read_csv(SOURCE_RESULTS / "detections.csv")
    by_frame = defaultdict(list)
    accepted = []
    for row in detections:
        if float(row["confidence"]) > np.float32(THRESHOLD):
            accepted.append(row)
            by_frame[int(row["frame_index"])].append(coordinates(row))
    known_frames = defaultdict(list)
    for row in detections:
        frame = int(row["frame_index"])
        if frame in CASES:
            known_frames[frame].append(coordinates(row))

    valid = [row for row in frames if row["status"] == "processed"]
    mapping = [int(row["frame_index"]) for row in valid]
    recovery = BASE / "recovery_work"
    if mapping != json.loads((recovery / "source_indices.json").read_text()):
        raise RuntimeError("Baseline frame mapping differs from the recovery video")
    offset = baseline["direct_opencv_prefix_frames"]
    if mapping[:offset] != list(range(offset)):
        raise RuntimeError("Unexpected baseline prefix mapping")

    for row in valid:
        row["person_count"] = len(by_frame.get(int(row["frame_index"]), ()))
    counts = Counter(row["person_count"] for row in valid)
    out = ROOT / "results"
    out.mkdir(exist_ok=False)
    write_csv(out / "frame_counts.csv", frames)
    write_csv(out / "detections.csv", accepted)

    width, height = baseline["resolution"]
    fps = baseline["source_fps"]
    video = out / "detections.mp4"
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video),
    ]
    model = YOLO(str(BASE / baseline["weights"]))
    checks = []
    sample_frames = set(mapping[::1000]) | CASES.keys()
    segments = [(baseline["source"], mapping[:offset]),
                (str(recovery / "decoded.mkv"), mapping[offset:])]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for source, indices in segments:
                capture = cv2.VideoCapture(source)
                try:
                    for frame in indices:
                        ok, image = capture.read()
                        if not ok:
                            raise RuntimeError(f"Cannot decode source frame {frame}")
                        boxes = by_frame.get(frame, [])
                        after = annotated(image, boxes)
                        if frame in sample_frames:
                            result = model.predict(image, conf=THRESHOLD, classes=[0],
                                                   device="cpu", verbose=False)[0]
                            fresh = result.boxes.data.cpu().numpy()[:, :5].tolist()
                            matches = len(fresh) == len(boxes) and np.allclose(
                                sorted(fresh), sorted(boxes), atol=0.002, rtol=0
                            )
                            if not matches:
                                raise RuntimeError(f"Direct inference differs at frame {frame}")
                            checks.append(frame)
                        if frame in CASES:
                            before = annotated(image, known_frames[frame])
                            panel = np.concatenate([before, after], axis=1)
                            for x, label in [(10, "Baseline 0.25"), (width + 10, "Threshold 0.35")]:
                                cv2.putText(panel, label, (x, height - 12), cv2.FONT_HERSHEY_SIMPLEX,
                                            0.6, (255, 255, 255), 2)
                            cv2.imencode(".png", panel)[1].tofile(str(out / f"{CASES[frame]}_{frame}.png"))
                        encoder.stdin.write(after.tobytes())
                finally:
                    capture.release()
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Video encoding failed")

    probe = cv2.VideoCapture(str(video))
    try:
        if int(probe.get(cv2.CAP_PROP_FRAME_COUNT)) != len(valid) or not probe.read()[0]:
            raise RuntimeError("Unexpected frame count in the result video")
    finally:
        probe.release()
    summary = {
        "method": "Filter baseline confidence scores for all frames and confirm with direct inference on sampled frames",
        "source": baseline["source"],
        "source_sha256": baseline["source_sha256"],
        "weights_sha256": baseline["weights_sha256"],
        "baseline_conf": baseline["predict_options"]["conf"],
        "conf": THRESHOLD,
        "processed_frames": len(valid),
        "decode_failed_frame_indices": baseline["decode_failed_frame_indices"],
        "baseline_frames_with_detection": baseline["frames_with_detection"],
        "frames_with_detection": len(valid) - counts[0],
        "baseline_total_frame_detections": len(detections),
        "total_frame_detections": len(accepted),
        "frames_by_person_count": dict(sorted(counts.items())),
        "direct_inference_checks": checks,
        "examples": {frame: {"before": known_frames[frame], "after": by_frame.get(frame, [])}
                     for frame in CASES},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

