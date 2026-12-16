# -*- coding: utf-8 -*-
"""最小验证脚本：确认 MediaPipe PoseLandmarker（Tasks API）能正常检测姿态。

运行：python verify_pose.py
"""
import os

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "pose_landmarker_lite.task")
IMAGE_PATH = os.path.join(BASE_DIR, "data", "test_person.jpg")


def main():
    base = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=2,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    detector = vision.PoseLandmarker.create_from_options(options)

    img_bgr = cv2.imread(IMAGE_PATH)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    result = detector.detect(mp_image)
    n = len(result.pose_landmarks)
    print("检测到人数:", n)
    for i, landmarks in enumerate(result.pose_landmarks):
        print("  人{}: {} 个关键点".format(i, len(landmarks)))
        # 打印左肩/左肘/左腕三个点的坐标，验证关键点索引
        for idx, name in [(11, "左肩"), (13, "左肘"), (15, "左腕")]:
            p = landmarks[idx]
            print("    {} (idx={}): x={:.3f} y={:.3f} visibility={:.3f}".format(
                name, idx, p.x, p.y, p.visibility))

    detector.close()
    print("验证通过")


if __name__ == "__main__":
    main()
