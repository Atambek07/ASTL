"""Сэмпл кадров с рамками детекций + гистограмма позиций по ширине кадра."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import yaml
import cv2
from detector import TFLiteDetector, draw_frame

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
det = TFLiteDetector(cfg)

cap = cv2.VideoCapture("test_video.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# кадры для сохранения (по времени): 0с, 10с, 20с, 35с, 50с, 58с
sample_secs = [0, 10, 20, 35, 50, 58]
bins = np.zeros(10)
n_samples = 0

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
fi = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = fi / fps
    if int(t) in sample_secs:
        batch = det.infer(frame)
        # гистограмма центров по ширине
        if len(batch.boxes):
            centers = (batch.boxes[:, 0] + batch.boxes[:, 2]) / 2 / frame.shape[1]
            bins += np.histogram(centers, bins=10, range=(0, 1))[0]
        canvas = draw_frame(frame, batch, {}, {}, 0, 0, "snapshot", 0.5)
        out = f"/tmp/opencode/frame_{int(t)}s.jpg"
        cv2.imwrite(out, canvas)
        print("saved", out, "detections:", len(batch.class_ids))
        sample_secs.remove(int(t))
    fi += 1
    if fi >= total:
        break

print("\nРаспределение центров объектов по ширине кадра (10 бинов, 0=левый край, 1=правый):")
labels = [f"{i*10}-{i*10+10}%" for i in range(10)]
for lab, v in zip(labels, bins):
    print(f"  {lab:>12}: {int(v)}")
