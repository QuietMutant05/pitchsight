"""Fine-tune a YOLO26 pose model to find the 32 pitch landmarks.

Data: Roboflow Universe "football-field-detection" (roboflow-jvuqo/football-field-detection-f07vi,
version 14, CC BY 4.0). Download it in YOLOv8-pose format and point --data at its data.yaml.

Tips that matter (from the Roboflow calibration write-up): no mosaic augmentation,
keep the 32-point flip_idx so horizontal flips swap left/right landmarks.
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo26n-pose.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    YOLO(a.model).train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=16, mosaic=0.0,
                        device=a.device, project="runs", name="pitch", exist_ok=True, patience=25)


if __name__ == "__main__":
    main()
