"""Verify that the CLIP experiment and the prior 0.35 run use the same YOLO candidates."""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEYS = ("frame_index", "x1", "y1", "x2", "y2", "confidence")
CASES = {"3793", "51777", "53676"}


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def coordinates(rows):
    return Counter(tuple(row[key] for key in KEYS) for row in rows)


def verify(result_dir, control, labels, exclude_cases=False):
    scores = load(result_dir / "candidate_scores.csv")
    frames = load(result_dir / "frame_counts.csv")
    frame_ids = {row["frame_index"] for row in frames if row["status"] == "processed"}
    yolo_passed = [row for row in scores if row["decision"] != "below_yolo_conf"]
    assert coordinates(yolo_passed) == coordinates(row for row in control if row["frame_index"] in frame_ids)
    kept = [row for row in scores if row["decision"] == "keep"]
    assert kept == load(result_dir / "detections.csv")
    counts = Counter(row["frame_index"] for row in kept)
    assert all(int(row["person_count"]) == counts[row["frame_index"]]
               for row in frames if row["status"] == "processed")

    if exclude_cases:
        frame_ids -= CASES
        scores = [row for row in scores if row["frame_index"] in frame_ids]
    by_id = {row["candidate_id"]: row for row in scores}
    measures = {}
    for group in sorted({row["group"] for row in labels}):
        group_labels = [row for row in labels if row["group"] == group]
        labeled = Counter()
        for row in group_labels:
            score = by_id[row["candidate_id"]]
            labeled[(row["label"], score["decision"])] += 1
        measures[group] = [
            {"label": label, "baseline": sum(n for (c, _), n in labeled.items() if c == label),
             "yolo_035": labeled[label, "keep"] + labeled[label, "reject_clip"],
             "yolo_clip": labeled[label, "keep"]}
            for label in sorted({row["label"] for row in group_labels})
        ]
    rejected = [row["candidate_id"] for row in scores if row["decision"] == "reject_clip"]
    return {
        "frames": len(frame_ids), "baseline_boxes": len(scores),
        "yolo_035_boxes": sum(row["decision"] != "below_yolo_conf" for row in scores),
        "yolo_clip_boxes": sum(row["decision"] == "keep" for row in scores),
        "clip_rejected": rejected,
        "clip_rejected_without_visual_label": sorted(set(rejected) - {row["candidate_id"] for row in labels}),
        "visual_review": measures,
    }


if __name__ == "__main__":
    control = load(ROOT.parent / "conf_035" / "results" / "detections.csv")
    result = {
        "tuning_sample": verify(ROOT / "results_final", control, load(ROOT / "review_labels.csv")),
        "offset_sample_without_repeated_examples": verify(
            ROOT / "results_offset", control, load(ROOT / "offset_labels.csv"), exclude_cases=True
        ),
    }
    print(json.dumps(result, indent=2))
