"""Run the person/ball detector once over a clip and cache raw detections.

Caching lets every later stage (tracking, teams, homography, tactics) be
re-run in seconds without touching the GPU/CPU-heavy detector again.
"""
import argparse
import numpy as np
import cv2
from ultralytics import YOLO

COCO_PERSON, COCO_BALL = 0, 32


def detect_video(model, video_path: str, imgsz: int = 1280, conf: float = 0.15, log=None) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    rows = []  # frame, x1, y1, x2, y2, conf, is_ball
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, imgsz=imgsz, conf=conf, classes=[COCO_PERSON, COCO_BALL], verbose=False)[0]
        b = r.boxes
        for xyxy, c, k in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
            rows.append([i, *xyxy, c, 1 if int(k) == COCO_BALL else 0])
        i += 1
        if log and i % 50 == 0:
            log(f"frame {i}")
    cap.release()
    return np.array(rows, dtype=np.float32).reshape(-1, 7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--model", default="yolo26m.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.15)
    a = ap.parse_args()
    model = YOLO(a.model)
    cap = cv2.VideoCapture(a.video)
    rows = []  # frame, x1, y1, x2, y2, conf, cls
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, classes=[COCO_PERSON, COCO_BALL], verbose=False)[0]
        b = r.boxes
        for xyxy, c, k in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()):
            rows.append([i, *xyxy, c, 1 if int(k) == COCO_BALL else 0])
        i += 1
        if i % 50 == 0:
            print("frame", i, flush=True)
    np.save(a.out, np.array(rows, dtype=np.float32))
    print("done", i, "frames", len(rows), "detections")


if __name__ == "__main__":
    main()
