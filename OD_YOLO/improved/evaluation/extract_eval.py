import json
import sys
from collections import defaultdict
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
PROJECT = OUTPUT.parent.parent
IMPROVED = PROJECT / "improved"
sys.path.insert(0, str(IMPROVED))
from run_yolo_clip import ClipVerifier, REFINED_PROMPTS, crop_candidate, read_csv, video_frames
import cv2
from PIL import Image, ImageDraw

FRAMES = [63, 3810, 8057, 12160, 16063, 18268, 23264, 26769, 30069, 34570,
          38820, 44120, 48170, 50570, 51820, 52220, 53070, 53820]

def extract():
    base = PROJECT / "baseline"
    results = base / "results"
    summary = json.loads((results / "summary.json").read_text())
    ids = [int(row["frame_index"]) for row in read_csv(results / "frame_counts.csv") if row["status"] == "processed"]
    recover = base / "recovery_work"
    assert ids == json.loads((recover / "source_indices.json").read_text())
    forbidden = {int(row["frame_index"]) for variant in ("results_final", "results_offset")
                 for row in read_csv(IMPROVED / variant / "frame_counts.csv")}
    assert not set(FRAMES) & forbidden
    split = summary["direct_opencv_prefix_frames"]
    OUTPUT.mkdir(exist_ok=True)
    raw = OUTPUT / "frames"
    raw.mkdir(exist_ok=True)
    source = sys.argv[1] if len(sys.argv) > 1 else summary["source"]
    segments = [(source, ids[:split]), (recover / "decoded.mkv", ids[split:])]
    for frame, image in video_frames(segments, set(FRAMES), sequential=False):
        cv2.imencode(".png", image)[1].tofile(str(raw / f"{frame}.png"))
    assert len(list(raw.glob("*.png"))) == len(FRAMES)
    for start in range(0, len(FRAMES), 3):
        sheet = Image.new("RGB", (664, 1164), "white")
        draw = ImageDraw.Draw(sheet)
        for i, frame in enumerate(FRAMES[start:start+3]):
            y0 = i * 388 + 24
            image = Image.open(raw / f"{frame}.png").convert("RGB")
            sheet.paste(image, (24, y0))
            draw.text((0, y0-16), str(frame), fill="black")
            for x in range(50, 640, 50):
                draw.text((24+x-6, y0-15), str(x), fill="black")
                for y in range(50, 360, 50):
                    draw.point((24+x, y0+y), fill="white")
            for y in range(50, 360, 50):
                draw.text((1, y0+y-5), str(y), fill="black")
        sheet.save(OUTPUT / f"sheet_{start//3+1}.jpg", quality=92)

if __name__ == "__main__":
    extract()
