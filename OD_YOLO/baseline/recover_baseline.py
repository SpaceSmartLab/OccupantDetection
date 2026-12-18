import argparse
import csv
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import imageio_ffmpeg

from run_baseline import sha256


def prepare(source, work, offset, fps, ffmpeg):
    clip = work / 'decoded.mkv'
    log = work / 'source_decode.log'
    with log.open('wb') as diagnostics:
        subprocess.run([
            ffmpeg, '-hide_banner', '-nostats', '-i', str(source), '-map', '0:v:0',
            '-vf', f'showinfo=checksum=0,trim=start_frame={offset},setpts=N/({fps}*TB)',
            '-fps_mode', 'passthrough', '-an', '-c:v', 'ffv1', '-level', '3', str(clip),
        ], stderr=diagnostics, check=True)
    diagnostics = log.read_text(encoding='utf-8', errors='replace')
    frames = re.findall(r'ShowInfo[^\n]*?\bn:\s*(\d+)\s+pts:\s*(-?\d+)', diagnostics, re.IGNORECASE)
    time_base = re.search(r'config in time_base: (\d+)/(\d+)', diagnostics)
    if not frames or not time_base:
        raise RuntimeError('FFmpeg frame timestamps unavailable')
    numerator, denominator = map(int, time_base.groups())
    times = [(int(pts) - int(frames[0][1])) * numerator / denominator for _, pts in frames]
    indices = [round(stamp * fps) for stamp in times]
    if (
        any(int(number) != index for index, (number, _) in enumerate(frames))
        or any(abs(stamp * fps - index) > 0.001 for stamp, index in zip(times, indices))
        or any(right <= left for left, right in zip(indices, indices[1:]))
        or indices[:offset] != list(range(offset))
    ):
        raise RuntimeError('Decoded timestamps do not align with the source frame grid')
    (work / 'source_indices.json').write_text(json.dumps(indices), encoding='utf-8')
    return clip, indices


def collect(segments, out, indices, fps, expected):
    by_frame = Counter()
    distribution = Counter()
    with (out / 'detections.csv').open('w', encoding='utf-8', newline='') as handle:
        boxes = csv.writer(handle)
        boxes.writerow(['frame_index', 'time_s', 'x1', 'y1', 'x2', 'y2', 'confidence'])
        for offset, segment in segments:
            with (segment / 'detections.csv').open(encoding='utf-8', newline='') as raw:
                for row in csv.DictReader(raw):
                    frame = indices[offset + int(row['frame_index'])]
                    boxes.writerow([frame, f'{frame / fps:.6f}', *(row[key] for key in ('x1', 'y1', 'x2', 'y2', 'confidence'))])
                    by_frame[frame] += 1
    with (out / 'frame_counts.csv').open('w', encoding='utf-8', newline='') as handle:
        output = csv.writer(handle)
        output.writerow(['frame_index', 'time_s', 'person_count', 'status', 'output_frame_index'])
        decoded = dict(zip(indices, range(len(indices))))
        for frame in range(expected):
            if frame in decoded:
                distribution[by_frame[frame]] += 1
                output.writerow([frame, f'{frame / fps:.6f}', by_frame[frame], 'processed', decoded[frame]])
            else:
                output.writerow([frame, f'{frame / fps:.6f}', '', 'decode_failed', ''])
    for offset, segment in segments:
        with (segment / 'frame_counts.csv').open(encoding='utf-8', newline='') as raw:
            for index, row in enumerate(csv.DictReader(raw)):
                if index != int(row['frame_index']) or by_frame[indices[offset + index]] != int(row['person_count']):
                    raise RuntimeError('Detection and frame count CSVs disagree')
    return by_frame, distribution


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prefix', type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    out = args.output.resolve()
    source = args.source.resolve(strict=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    source_video = cv2.VideoCapture(str(source))
    fps = source_video.get(cv2.CAP_PROP_FPS)
    expected = int(source_video.get(cv2.CAP_PROP_FRAME_COUNT))
    source_video.release()
    offset = 0
    if args.prefix:
        with (args.prefix / 'frame_counts.csv').open(encoding='utf-8', newline='') as raw:
            offset = sum(1 for _ in csv.DictReader(raw))
        prefix_video = cv2.VideoCapture(str(args.prefix / 'detections.mp4'))
        prefix_frames = int(prefix_video.get(cv2.CAP_PROP_FRAME_COUNT))
        prefix_video.release()
        if not offset or prefix_frames != offset:
            raise RuntimeError('The prefix video and CSV frame counts disagree')
    work.mkdir(parents=True, exist_ok=True)
    clip = work / 'decoded.mkv'
    index_file = work / 'source_indices.json'
    if index_file.exists():
        indices = json.loads(index_file.read_text(encoding='utf-8'))
    else:
        clip, indices = prepare(source, work, offset, fps, ffmpeg)
    if not indices or indices[-1] >= expected:
        raise RuntimeError('Invalid source frame mapping')
    tail = work / 'inference'
    if not (tail / 'summary.json').exists():
        subprocess.run([
            sys.executable, str(Path(__file__).with_name('run_baseline.py')),
            str(clip), '--output', str(tail),
        ], check=True)
    tail_summary = json.loads((tail / 'summary.json').read_text(encoding='utf-8'))
    if offset + tail_summary['processed_frames'] != len(indices):
        raise RuntimeError('Not all decodable source frames were processed')
    segments = [(0, args.prefix.resolve())] if args.prefix else []
    segments.append((offset, tail))
    out.mkdir(parents=True, exist_ok=False)
    by_frame, distribution = collect(segments, out, indices, fps, expected)
    playlist = work / 'segments.txt'
    playlist.write_text(''.join(f"file '{(segment / 'detections.mp4').as_posix()}'\n" for _, segment in segments), encoding='utf-8')
    video = out / 'detections.mp4'
    subprocess.run([
        ffmpeg, '-hide_banner', '-loglevel', 'error', '-f', 'concat', '-safe', '0',
        '-i', str(playlist), '-c', 'copy', '-movflags', '+faststart', str(video),
    ], check=True)
    validation = subprocess.run([
        ffmpeg, '-hide_banner', '-loglevel', 'error', '-xerror', '-nostats', '-progress',
        'pipe:1', '-i', str(video), '-map', '0:v:0', '-f', 'null', '-',
    ], check=True, capture_output=True, text=True)
    if int(re.findall(r'^frame=(\d+)$', validation.stdout, re.MULTILINE)[-1]) != len(indices):
        raise RuntimeError('Final video frame count mismatch')
    missing = sorted(set(range(expected)).difference(indices))
    settings = {key: tail_summary[key] for key in (
        'weights', 'weights_sha256', 'python', 'ultralytics', 'torch', 'opencv', 'device',
        'processor', 'predict_options', 'effective_model_end2end', 'resolution',
    )}
    summary = {
        **settings, 'source': str(source), 'source_sha256': sha256(source), 'source_fps': fps,
        'source_frame_count_metadata': expected, 'processed_frames': len(indices),
        'direct_opencv_prefix_frames': offset, 'ffmpeg_recovery_segment_frames': len(indices) - offset,
        'decode_failed_frame_indices': missing, 'verified_output_frames': len(indices),
        'frames_by_person_count': dict(sorted(distribution.items())),
        'frames_with_detection': len(by_frame), 'total_frame_detections': by_frame.total(),
        'mean_detections_per_processed_frame': by_frame.total() / len(indices),
        'max_detections_per_frame': max(distribution),
        'ffmpeg_recovery_segment_mean_model_inference_ms_per_frame': tail_summary['mean_model_inference_ms_per_frame'],
    }
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)


if __name__ == '__main__':
    main()
