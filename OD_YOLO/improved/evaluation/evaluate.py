"""Evaluate the fixed YOLO and CLIP conditions on manually labeled CCTV frames."""
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from run_yolo_clip import ClipVerifier, REFINED_PROMPTS, crop_candidate, read_csv, write_csv
import cv2
import numpy as np

PROJECT = OUT.parent.parent
CONDITIONS = ("YOLO26 0.25", "YOLO26 0.35", "YOLO26 0.35 + CLIP")
COORDS = ("x1", "y1", "x2", "y2")


def iou(left, right):
    ax, ay, bx, by = (float(left[k]) for k in COORDS)
    cx, cy, dx, dy = (float(right[k]) for k in COORDS)
    overlap = max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))
    return overlap / ((bx - ax) * (by - ay) + (dx - cx) * (dy - cy) - overlap)


def match(predictions, truth, threshold):
    available = list(truth)
    matches, remaining = [], []
    for pred in predictions:
        scores = [iou(pred, gt) for gt in available]
        index = max(range(len(scores)), key=scores.__getitem__, default=None)
        if index is None or scores[index] < threshold:
            remaining.append(pred)
        else:
            matches.append((pred, available.pop(index), scores[index]))
    return matches, remaining


def ratio(numerator, denominator, name, total_name):
    return (f"{name} {numerator}건 / {total_name} {denominator}건 ({numerator / denominator:.1%})"
            if denominator else f"{name} {numerator}건 / {total_name} 0건 (산출 불가)")


def save_report(table, frame_ids):
    headers = "".join(f"<th scope='col'>{escape(text)}</th>" for text in ("지표", *CONDITIONS))
    body = "\n".join(
        "<tr><th scope='row'>" + escape(row[0]) + "</th>"
        + "".join(f"<td>{escape(cell)}</td>" for cell in row[1:]) + "</tr>"
        for row in table
    )
    frames = ", ".join(f"{frame:,}" for frame in frame_ids)
    report = f"""<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>YOLO26 + CLIP 재실자 탐지 평가표</title>
<style>
body {{ font: 16px/1.65 system-ui, sans-serif; max-width: 1100px; margin: 2.5rem auto; padding: 0 1.25rem; color: #172637; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 2rem; }}
th,td {{ padding: .7rem .85rem; text-align: left; border: 1px solid #b7c6d3; }}
thead {{ background: #e5eef6; }} tbody th {{ background: #f4f7fa; }}
a {{ color: #174d7d; }}
</style>
<h1>YOLO26 + CLIP 재실자 탐지 평가표</h1>
<p>같은 CCTV 영상에서 기존 CLIP 표본과 프레임 번호가 겹치지 않는 {len(frame_ids)}프레임을 평가했다.
외투가 걸린 장면이 포함되도록 후반부 프레임을 더 골랐다. 원본 화면을 보고 정답 박스를 표시한 뒤 세 조건을 비교했다.</p>
<table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table>
<h2>판정 기준</h2>
<ul>
<li>의자는 기존 오탐이 있었던 화면 왼쪽의 두 좌석을 대상으로 했다. 의자나 외투가 걸린 빈 의자를 프레임마다 한 번 관측한 것으로 계산했다. 착석 중인 좌석은 해당 프레임의 의자 관측에서 제외했다.</li>
<li>사람은 화면 전체에서 확인했고, 보이는 범위에 박스를 표시했다. 사람 예측과 사람 정답을 IoU 0.50 이상에서 탐지 점수 순으로 일대일 매칭했다. 사람과 매칭되지 않은 예측을 의자 정답과 IoU 0.30 이상에서 일대일 매칭했다.</li>
<li>책상, 칸막이, 의자 또는 다른 사람에 의해 신체 일부가 뚜렷하게 가린 착석자를 부분 가림으로 표시했다. 영상 가장자리에서 잘린 것만으로 부분 가림으로 분류하지 않았다.</li>
<li>인원수 MAE는 각 프레임에서 전체 사람 검출 수와 화면에 보이는 실제 사람 수의 절대 차이를 평균했다.</li>
<li>기존 CLIP 기준(빈 의자 0.01, 외투 0.05)을 고정했다. 같은 녹화로 진행한 소규모 표본 평가이며, 인원이 0명인 프레임은 이 표본에 없었다.</li>
</ul>
<p>원본 프레임 번호(0부터 시작) · {frames}</p>
<p><a href="evaluation_table.csv">평가표 CSV</a> · <a href="per_frame.csv">프레임별 집계와 박스 매칭</a> ·
<a href="ground_truth.csv">정답 라벨</a> · <a href="predictions.csv">YOLO 박스와 CLIP 점수</a></p>
</html>"""
    (OUT / "evaluation_table.html").write_text(report, encoding="utf-8")


def run():
    raw = OUT / "frames"
    frame_ids = sorted(int(file.stem) for file in raw.glob("*.png"))
    selected = set(frame_ids)
    labels = read_csv(OUT / "ground_truth.csv")
    ground_truth = defaultdict(list)
    for row in labels:
        frame = int(row["frame_index"])
        assert frame in selected
        x1, y1, x2, y2 = (int(row[k]) for k in COORDS)
        assert 0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 360
        ground_truth[frame].append(row)

    by_frame = defaultdict(list)
    base = PROJECT / "baseline" / "results"
    for row in read_csv(base / "detections.csv"):
        frame = int(row["frame_index"])
        if frame in selected:
            row["prediction_id"] = f"{frame}-{len(by_frame[frame]) + 1}"
            by_frame[frame].append(row)
    control = PROJECT / "conf_035" / "results" / "detections.csv"
    fields = ("frame_index", *COORDS, "confidence")
    key = lambda row: tuple(row[field] for field in fields)
    assert Counter(key(row) for rows in by_frame.values() for row in rows if float(row["confidence"]) >= 0.35) == Counter(
        key(row) for row in read_csv(control) if int(row["frame_index"]) in selected
    )

    verifier = ClipVerifier(REFINED_PROMPTS)
    boxes, crops = [], []
    for frame in frame_ids:
        image = cv2.imdecode(np.fromfile(str(raw / f"{frame}.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Cannot read evaluation frame {frame}")
        overlay = image.copy()
        for gt in ground_truth[frame]:
            x1, y1, x2, y2 = (int(gt[k]) for k in COORDS)
            color = {"person": (100, 235, 100), "chair": (250, 190, 60), "coat_chair": (60, 175, 250)}[gt["label"]]
            cv2.rectangle(overlay, (x1, y1), (x2 - 1, y2 - 1), color, 1)
            cv2.putText(overlay, gt["object_id"], (x1, max(y1 - 4, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        annotated = OUT / "annotated"
        annotated.mkdir(exist_ok=True)
        cv2.imencode(".png", overlay)[1].tofile(str(annotated / f"{frame}.png"))
        for row in by_frame[frame]:
            if float(row["confidence"]) >= 0.35:
                boxes.append(row)
                crops.append(crop_candidate(image, row))
    for start in range(0, len(boxes), 16):
        for row, (person, chair, coat) in zip(boxes[start:start+16], verifier.score(crops[start:start+16]), strict=True):
            row.update(clip_person=person, clip_chair=chair, clip_coat=coat,
                       clip_keep=(chair - person < 0.01 and coat - person < 0.05))

    detail, result = [], {}
    for condition in CONDITIONS:
        total = Counter()
        errors = []
        for frame in frame_ids:
            truth = ground_truth[frame]
            people = [row for row in truth if row["label"] == "person"]
            chairs = [row for row in truth if row["label"] in ("chair", "coat_chair")]
            candidates = sorted(by_frame[frame], key=lambda row: -float(row["confidence"]))
            if condition != CONDITIONS[0]:
                candidates = [row for row in candidates if float(row["confidence"]) >= 0.35]
            if condition == CONDITIONS[2]:
                candidates = [row for row in candidates if row["clip_keep"]]
            matched_people, unmatched = match(candidates, people, 0.50)
            matched_chairs, other = match(unmatched, chairs, 0.30)
            counts = Counter(gt["label"] for _, gt, _ in matched_chairs)
            seated = [row for row in people if row["seated"] == "1"]
            partial = [row for row in seated if row["partial"] == "1"]
            detected = [gt for _, gt, _ in matched_people]
            record = {
                "condition": condition, "frame_index": frame, "chair_fp": counts["chair"],
                "chair_seen": sum(row["label"] == "chair" for row in chairs),
                "coat_chair_fp": counts["coat_chair"],
                "coat_chair_seen": sum(row["label"] == "coat_chair" for row in chairs),
                "seated_tp": sum(row in detected for row in seated), "seated_seen": len(seated),
                "partial_tp": sum(row in detected for row in partial), "partial_seen": len(partial),
                "people_true": len(people), "people_predicted": len(candidates),
                "people_abs_error": abs(len(people) - len(candidates)),
                "person_matches": " ".join(f"{p['prediction_id']}={g['object_id']}@{v:.3f}" for p, g, v in matched_people),
                "chair_matches": " ".join(f"{p['prediction_id']}={g['object_id']}@{v:.3f}" for p, g, v in matched_chairs),
                "unmatched_predictions": " ".join(row["prediction_id"] for row in other),
            }
            total.update({k: v for k, v in record.items() if isinstance(v, int) and k != "frame_index"})
            errors.append(record["people_abs_error"])
            detail.append(record)
        result[condition] = dict(total, frames=len(frame_ids), mae=mean(errors))
    assert all(abs(item["mae"] - item["people_abs_error"] / len(frame_ids)) < 1e-9 for item in result.values())
    write_csv(OUT / "per_frame.csv", detail, list(detail[0]))
    score_fields = [*by_frame[next(iter(by_frame))][0].keys(),
                    "clip_person", "clip_chair", "clip_coat", "clip_keep"]
    write_csv(OUT / "predictions.csv", [r for rows in by_frame.values() for r in rows], list(dict.fromkeys(score_fields)))
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    table = []
    for name, num, den, positive, observed in [
        ("빈 의자 오탐률", "chair_fp", "chair_seen", "오탐", "관측"),
        ("외투가 걸린 빈 의자 오탐률", "coat_chair_fp", "coat_chair_seen", "오탐", "관측"),
        ("전체 착석자 재현율", "seated_tp", "seated_seen", "검출", "정답"),
        ("부분 가림 착석자 재현율", "partial_tp", "partial_seen", "검출", "정답"),
    ]:
        table.append((name, *(ratio(result[c][num], result[c][den], positive, observed) for c in CONDITIONS)))
    table.append(("인원수 MAE", *(f"{result[c]['people_abs_error']}명 / {len(frame_ids)}프레임 ({result[c]['mae']:.2f}명/프레임)"
                                  for c in CONDITIONS)))
    write_csv(OUT / "evaluation_table.csv", [dict(zip(("지표", *CONDITIONS), row)) for row in table], ["지표", *CONDITIONS])
    save_report(table, frame_ids)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run()
