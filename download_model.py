# -*- coding: utf-8 -*-
"""下载 MediaPipe 姿态估计模型（pose_landmarker_lite.task）。

模型已随项目内置在 models/ 目录，通常无需重新下载；
仅当模型文件缺失时运行本脚本：
    python download_model.py
"""

import os
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "pose_landmarker_lite.task")
URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")


def main():
    if os.path.exists(MODEL_PATH):
        print("模型已存在:", MODEL_PATH)
        return
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    print("正在下载模型 ...")
    urllib.request.urlretrieve(URL, MODEL_PATH)
    print("下载完成:", MODEL_PATH)


if __name__ == "__main__":
    main()
