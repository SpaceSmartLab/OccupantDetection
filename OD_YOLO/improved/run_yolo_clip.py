import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "deps"))
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

MODEL = "openai/clip-vit-base-patch32"
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
PROMPTS = {
    "person": ["a CCTV image of a person", "a person sitting at a desk",
               "a partially visible person sitting on a chair", "a person wearing a jacket"],
    "chair": ["an empty office chair", "an unoccupied chair in a room",
              "the back of an empty office chair"],
    "coat": ["a coat hanging on a wall hook", "an unworn jacket draped over furniture",
             "a hanging jacket with nobody inside it"],
}
REFINED_PROMPTS = {
    "person": [
        "a photo of a human sitting in an office chair",
        "a photo of a person working at a computer desk",
        "a photo of a person seated with their face or head visible",
        "a photo of a person standing or walking indoors",
        "a photo of a partially visible seated person",
    ],
    "chair": [
        "a photo of an empty black office chair with a headrest",
        "a photo of an unoccupied office chair behind a desk",
        "a photo of a chair back and headrest with no person",
    ],
    "coat": [
        "a photo of a black jacket draped over the back of an empty office chair",
        "a photo of clothing hanging on an office chair with no person",
        "a photo of a coat hanging on a hook with no person",
    ],
}
CASES = {3793, 51777, 53676}
COORDINATES = ("x1", "y1", "x2", "y2")


class ClipVerifier:
    def __init__(self, prompts):
        self.prompts = prompts
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(min(8, os.cpu_count() or 1))
        options = {"revision": REVISION, "local_files_only": True}
        self.model = CLIPModel.from_pretrained(
            MODEL, use_safetensors=False, weights_only=True, **options
        )
        self.model.to(self.device).eval()
        self.preprocess = CLIPImageProcessor.from_pretrained(MODEL, **options)
        tokenizer = CLIPTokenizer.from_pretrained(MODEL, **options)
        tokens = tokenizer(sum(prompts.values(), []), padding=True, return_tensors="pt")
        with torch.inference_mode():
            features = self.model.get_text_features(**tokens.to(self.device))
            features = torch.nn.functional.normalize(features)
            self.text = features

    @torch.inference_mode()
    def score(self, images):
        inputs = self.preprocess(images, return_tensors="pt").to(self.device)
        features = torch.nn.functional.normalize(self.model.get_image_features(**inputs))
        similarities = features @ self.text.T
        groups = similarities.split([len(p) for p in self.prompts.values()], dim=1)
        return torch.stack([group.max(dim=1).values for group in groups], dim=1).cpu().tolist()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def crop_candidate(image, detection):
    x1, y1, x2, y2 = (float(detection[key]) for key in COORDINATES)
    dx, dy = (x2 - x1) * 0.10, (y2 - y1) * 0.10
    h, w = image.shape[:2]
    crop = image[max(0, math.floor(y1 - dy)):min(h, math.ceil(y2 + dy)),
                 max(0, math.floor(x1 - dx)):min(w, math.ceil(x2 + dx))]
    if not crop.size:
        raise ValueError(f"Empty crop for candidate {detection}")
    rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    side = max(rgb.size)
    return ImageOps.pad(rgb, (side, side), color=(123, 117, 104))


def video_frames(segments, selected, sequential):
    for source, mapping in segments:
        if not mapping or not selected.intersection(mapping):
            continue
        capture = cv2.VideoCapture(str(source))
        try:
            if not capture.isOpened():
                raise RuntimeError(f"Cannot open {source}")
            for index, frame in enumerate(mapping):
                needed = frame in selected
                if not sequential:
                    if not needed:
                        continue
                    if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                        raise RuntimeError(f"Cannot seek to frame {frame}")
                if not capture.grab():
                    raise RuntimeError(f"Cannot read frame {frame}")
                if needed:
                    ok, image = capture.retrieve()
                    if not ok:
                        raise RuntimeError(f"Cannot decode frame {frame}")
                    yield frame, image
        finally:
            capture.release()


def draw(image, boxes, title):
    canvas = image.copy()
    for row in boxes:
        x1, y1, x2, y2 = (round(float(row[k])) for k in COORDINATES)
        color = (80, 220, 80)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, f"person {float(row['confidence']):.2f}", (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (300, 28), (0, 0, 0), -1)
    cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return canvas


def contact_sheets(output, items, prefix="review"):
    # The review sheet omits model scores so labels can be assigned by appearance.
    for start in range(0, len(items), 80):
        canvas = Image.new("RGB", (1000, 1250), "white")
        labels = ImageDraw.Draw(canvas)
        for i, (row, image) in enumerate(items[start:start + 80]):
            x, y = (i % 8) * 125, (i // 8) * 125
            canvas.paste(image.resize((106, 106)), (x + 9, y))
            labels.text((x + 7, y + 107), row["candidate_id"], fill="black")
        canvas.save(output / f"{prefix}_{start // 80 + 1:02d}.jpg", quality=93)


def run(args):
    baseline = args.project / "baseline"
    source_results = baseline / "results"
    metadata = json.loads((source_results / "summary.json").read_text(encoding="utf-8"))
    frames = read_csv(source_results / "frame_counts.csv")
    detections = read_csv(source_results / "detections.csv")
    mapping = [int(row["frame_index"]) for row in frames if row["status"] == "processed"]
    recovery = baseline / "recovery_work"
    if mapping != json.loads((recovery / "source_indices.json").read_text()):
        raise RuntimeError("Baseline frame mapping differs from the recovery video")
    offset = metadata["direct_opencv_prefix_frames"]
    segments = [(metadata["source"], mapping[:offset]), (recovery / "decoded.mkv", mapping[offset:])]
    selected = set(mapping if args.full else mapping[args.offset::args.stride]) | CASES
    chair_margin = args.chair_margin if args.margin is None else args.margin
    coat_margin = args.coat_margin if args.margin is None else args.margin

    by_frame = defaultdict(list)
    for row in detections:
        frame = int(row["frame_index"])
        if frame in selected:
            row["candidate_id"] = f"{frame}-{len(by_frame[frame]) + 1}"
            by_frame[frame].append(row)

    prompts = PROMPTS if args.prompts == "initial" else REFINED_PROMPTS
    verifier = ClipVerifier(prompts)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    review, examples, pending, scored = [], {}, [], []

    def flush():
        if not pending:
            return
        scores = verifier.score([image for _, image in pending])
        for (row, image), (person, chair, coat) in zip(pending, scores, strict=True):
            margin = max(chair, coat) - person
            above_conf = float(row["confidence"]) >= args.conf
            chair_reject = chair - person >= chair_margin
            coat_reject = coat - person >= coat_margin
            row.update(clip_person=person, clip_chair=chair, clip_coat=coat,
                       clip_negative_margin=margin, clip_negative="chair" if chair > coat else "coat",
                       clip_trigger=("chair+coat" if chair_reject and coat_reject else
                                     "chair" if chair_reject else "coat" if coat_reject else ""),
                       decision=("below_yolo_conf" if not above_conf else
                                 "reject_clip" if chair_reject or coat_reject else "keep"))
            scored.append(row)
            if not args.full or int(row["frame_index"]) in CASES:
                review.append((row, image))
        pending.clear()

    needed = (selected if not args.full else (set(by_frame) | CASES))
    for frame, image in video_frames(segments, needed, sequential=args.full):
        if frame in CASES:
            examples[frame] = image
        for row in by_frame.get(frame, ()):
            pending.append((row, crop_candidate(image, row)))
            if len(pending) >= args.batch:
                flush()
                if len(scored) % (args.batch * 100) == 0:
                    print(f"CLIP scored {len(scored):,} candidates", flush=True)
    flush()
    if len(scored) != sum(map(len, by_frame.values())) or set(examples) != CASES:
        raise RuntimeError("Missing scored candidates or representative frames")

    kept = [row for row in scored if row["decision"] == "keep"]
    kept_by_frame = defaultdict(int)
    for row in kept:
        kept_by_frame[int(row["frame_index"])] += 1
    frame_rows = [row for row in frames if int(row["frame_index"]) in selected
                  or (args.full and row["status"] == "decode_failed")]
    for row in frame_rows:
        if row["status"] == "processed":
            row["person_count"] = kept_by_frame[int(row["frame_index"])]
    fields = list(scored[0])
    write_csv(args.output / "candidate_scores.csv", scored, fields)
    write_csv(args.output / "detections.csv", kept, fields)
    write_csv(args.output / "frame_counts.csv", frame_rows, list(frames[0]))
    contact_sheets(args.output, review)
    contact_sheets(args.output, [(row, image) for row, image in review
                                 if row["decision"] == "reject_clip"], prefix="rejected")
    for frame, image in examples.items():
        boxes = by_frame[frame]
        panels = [draw(image, boxes, "YOLO26 conf 0.25"),
                  draw(image, [r for r in boxes if r["decision"] != "below_yolo_conf"],
                       f"YOLO26 conf {args.conf:.2f}"),
                  draw(image, [r for r in boxes if r["decision"] == "keep"], "YOLO26 + CLIP")]
        cv2.imencode(".jpg", np.hstack(panels))[1].tofile(str(args.output / f"comparison_{frame}.jpg"))
    summary = {
        "source": metadata["source"], "source_sha256": metadata["source_sha256"],
        "yolo_weights_sha256": metadata["weights_sha256"],
        "clip_model": MODEL, "clip_revision": REVISION, "clip_device": verifier.device,
        "crop_padding_fraction_per_side": 0.10, "prompts": prompts,
        "prompt_profile": args.prompts,
        "yolo_conf": args.conf, "clip_margin_thresholds": {"chair": chair_margin, "coat": coat_margin},
        "sampling_stride": None if args.full else args.stride,
        "sampling_offset": None if args.full else args.offset,
        "processed_frames": len(selected), "baseline_boxes": len(scored),
        "threshold_boxes": sum(row["decision"] != "below_yolo_conf" for row in scored),
        "clip_rejected_boxes": sum(row["decision"] == "reject_clip" for row in scored),
        "kept_boxes": len(kept), "frames_with_detection": len(kept_by_frame),
        "seconds_after_model_load": round(time.perf_counter() - started, 2),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rescore baseline YOLO26 boxes with frozen CLIP.")
    parser.add_argument("--project", type=Path, default=ROOT.parent)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--margin", type=float, help="Override both class-specific margins")
    parser.add_argument("--chair-margin", type=float, default=0.01)
    parser.add_argument("--coat-margin", type=float, default=0.05)
    parser.add_argument("--prompts", choices=("initial", "refined"), default="refined")
    parser.add_argument("--stride", type=int, default=250)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    margins = [m for m in (args.margin, args.chair_margin, args.coat_margin) if m is not None]
    if not (0.25 <= args.conf <= 1 and all(0 <= m <= 2 for m in margins)
            and 0 <= args.offset < args.stride and args.batch >= 1 and not (args.full and args.offset)):
        parser.error("Use conf in [0.25, 1], margins in [0, 2], a positive batch, and offset < stride.")
    run(args)
