import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    os.environ.setdefault('YOLO_CONFIG_DIR', str(base / 'ultralytics_config'))

    import cv2
    import imageio_ffmpeg
    import torch
    import ultralytics
    from ultralytics import YOLO

    source = args.source.resolve(strict=True)
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise RuntimeError(f'Cannot open video: {source}')
        fps = capture.get(cv2.CAP_PROP_FPS)
        expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if fps <= 0 or min(width, height) <= 0:
        raise RuntimeError('Invalid video metadata')

    model = YOLO(str(base / 'yolo26n.pt'))
    if model.names.get(0) != 'person':
        raise RuntimeError('Expected person at class ID 0')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    video = output / 'detections.mp4'
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    writer_command = [
        ffmpeg, '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
        '-pix_fmt', 'bgr24', '-s', f'{width}x{height}', '-r', str(fps),
        '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'veryfast',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video),
    ]
    counts = Counter()
    inference_ms = 0.0
    started = perf_counter()
    with (
        (output / 'frame_counts.csv').open('w', newline='', encoding='utf-8') as frames,
        (output / 'detections.csv').open('w', newline='', encoding='utf-8') as boxes,
        subprocess.Popen(writer_command, stdin=subprocess.PIPE) as writer,
    ):
        frame_rows = csv.writer(frames)
        box_rows = csv.writer(boxes)
        frame_rows.writerow(['frame_index', 'time_s', 'person_count'])
        box_rows.writerow(['frame_index', 'time_s', 'x1', 'y1', 'x2', 'y2', 'confidence'])
        results = model.predict(str(source), classes=[0], device=args.device, stream=True, verbose=False)
        try:
            for index, result in enumerate(results):
                if result.orig_shape != (height, width):
                    raise RuntimeError(f'Unexpected frame dimensions at frame {index}')
                stamp = f'{index / fps:.6f}'
                detections = result.boxes.cpu().numpy()
                count = len(detections)
                counts[count] += 1
                inference_ms += result.speed['inference']
                frame_rows.writerow([index, stamp, count])
                for xyxy, confidence in zip(detections.xyxy, detections.conf):
                    box_rows.writerow([index, stamp, *xyxy.tolist(), float(confidence)])
                writer.stdin.write(result.plot().tobytes())
                if (index + 1) % 300 == 0:
                    print(f'{index + 1}/{expected} frames', flush=True)
        finally:
            results.close()
            writer.stdin.close()
        if writer.wait():
            raise RuntimeError('FFmpeg video export failed')

    elapsed = perf_counter() - started
    processed = sum(counts.values())
    if not processed or (expected > 0 and processed != expected):
        raise RuntimeError(f'Expected {expected} source frames, processed {processed}')
    probe = cv2.VideoCapture(str(video))
    try:
        verified = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
        if not probe.read()[0] or verified != processed:
            raise RuntimeError(f'Output video has {verified} frames, expected {processed}')
    finally:
        probe.release()

    detections_total = sum(count * frames for count, frames in counts.items())
    predictor = model.predictor
    summary = {
        'source': str(source), 'source_sha256': sha256(source),
        'weights': 'yolo26n.pt', 'weights_sha256': sha256(base / 'yolo26n.pt'),
        'python': sys.version.split()[0], 'ultralytics': ultralytics.__version__,
        'torch': torch.__version__, 'opencv': cv2.__version__,
        'device': str(predictor.device), 'processor': os.environ.get('PROCESSOR_IDENTIFIER'),
        'predict_options': {key: getattr(predictor.args, key) for key in (
            'classes', 'conf', 'iou', 'imgsz', 'rect', 'vid_stride', 'max_det', 'half', 'augment', 'nms'
        ) if hasattr(predictor.args, key)},
        'effective_model_end2end': predictor.model.end2end,
        'resolution': [width, height], 'source_fps': fps,
        'source_frame_count_metadata': expected, 'processed_frames': processed,
        'duration_s_from_fps': processed / fps,
        'frames_by_person_count': dict(sorted(counts.items())),
        'frames_with_detection': processed - counts[0],
        'total_frame_detections': detections_total,
        'mean_detections_per_frame': detections_total / processed,
        'max_detections_per_frame': max(counts),
        'mean_model_inference_ms_per_frame': inference_ms / processed,
        'elapsed_s_including_annotation_and_encoding': elapsed,
    }
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
