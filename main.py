# -*- coding: utf-8 -*-
"""运动次数统计系统 —— 命令行入口。

基于 MediaPipe Pose，实时识别动作并统计次数。支持：
    - 摄像头实时统计：  python main.py --exercise pushup
    - 本地视频统计：    python main.py --exercise squat --source data/xxx.mp4
    - 单张图片检测：    python main.py --exercise pushup --source data/xxx.jpg

常用参数：
    --exercise  动作类型（pushup / squat / curl），默认 pushup
    --source    输入源：0 或 webcam 表示摄像头，否则为图片/视频路径
    --model     姿态模型文件路径（默认 models/pose_landmarker_lite.task）
    --output    保存结果（图片或视频）的路径
    --no-show   不弹出显示窗口（适合无界面环境 / 只保存结果）
    --conf      检测置信度阈值，默认 0.4

运行中快捷键（显示窗口时）：
    q 退出，r 重置计数
"""

import argparse
import os
import time

import cv2
import numpy as np
from mediapipe.tasks.python import vision

from pose_counter import (
    EXERCISES,
    PoseDetector,
    RepCounter,
    compute_angle,
    draw_angle_overlay,
    draw_hud,
    draw_pose,
    landmark_xy,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(BASE_DIR, "models", "pose_landmarker_lite.task")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HUD_HEIGHT = 150


def parse_args():
    p = argparse.ArgumentParser(description="基于 MediaPipe Pose 的运动次数统计")
    p.add_argument("--exercise", choices=list(EXERCISES.keys()), default="pushup",
                   help="动作类型")
    p.add_argument("--source", default="0",
                   help="输入源：0/webcam 表示摄像头，否则为图片或视频路径")
    p.add_argument("--model", default=DEFAULT_MODEL, help="姿态模型 .task 文件路径")
    p.add_argument("--output", default=None, help="输出图片/视频路径")
    p.add_argument("--no-show", action="store_true", help="不弹窗显示")
    p.add_argument("--conf", type=float, default=0.4, help="检测置信度阈值")
    p.add_argument("--max-frames", type=int, default=0, help="最多处理帧数（0=不限制）")
    return p.parse_args()


def is_image_path(path):
    return os.path.splitext(path)[1].lower() in IMAGE_EXTS


def compute_exercise_angle(landmarks, joints, width, height):
    """对多个观测关节求角度后取平均，返回平均角度和平均顶点坐标。"""
    angles = []
    vertex = None
    for ia, ib, ic in joints:
        a = landmark_xy(landmarks[ia], width, height)
        b = landmark_xy(landmarks[ib], width, height)
        c = landmark_xy(landmarks[ic], width, height)
        angles.append(compute_angle(a, b, c))
        vertex = b
    return float(np.mean(angles)), vertex


def run_stream(detector, exercise_cfg, cap, args, mirror=False):
    """处理视频流（摄像头 / 视频文件），实时统计并显示/保存。"""
    counter = RepCounter(exercise_cfg["down_thresh"], exercise_cfg["up_thresh"],
                         exercise_cfg["down_label"], exercise_cfg["up_label"])
    highlight = set()
    for triple in exercise_cfg["joints"]:
        highlight.update(triple)

    writer = None
    frame_idx = 0
    fps = 0.0
    last_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if mirror:
            frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]
        timestamp_ms = frame_idx * 33  # 按约 30fps 生成单调递增时间戳

        result = detector.detect_video(frame, timestamp_ms)
        angle = None
        vertex = None

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]  # 只统计画面中第一个人
            draw_pose(frame, landmarks, w, h, highlight)
            angle, vertex = compute_exercise_angle(landmarks, exercise_cfg["joints"], w, h)
            counter.update(angle)
            if vertex is not None:
                # 用第一个观测关节画角度高亮
                ia, ib, ic = exercise_cfg["joints"][0]
                a = landmark_xy(landmarks[ia], w, h)
                c = landmark_xy(landmarks[ic], w, h)
                draw_angle_overlay(frame, a, vertex, c, angle, exercise_cfg["angle_label"])

        # 帧率
        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - last_time, 1e-6)
        last_time = now

        display = draw_hud(frame, exercise_cfg["name"], exercise_cfg["angle_label"],
                           angle, counter, fps)

        if not args.no_show:
            cv2.imshow("运动次数统计 (q=退出 r=重置)", display)

        if args.output:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(args.output, fourcc, 20.0,
                                         (display.shape[1], display.shape[0]))
            writer.write(display)

        frame_idx += 1
        if args.max_frames and frame_idx >= args.max_frames:
            break

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            counter.reset()

    if writer is not None:
        writer.release()


def run_image(detector, exercise_cfg, args):
    """处理单张图片，绘制姿态与角度并保存。"""
    frame = cv2.imread(args.source)
    if frame is None:
        raise SystemExit("无法读取图片: {}".format(args.source))
    h, w = frame.shape[:2]
    result = detector.detect_image(frame)

    if result.pose_landmarks:
        landmarks = result.pose_landmarks[0]
        highlight = set()
        for triple in exercise_cfg["joints"]:
            highlight.update(triple)
        draw_pose(frame, landmarks, w, h, highlight)
        angle, vertex = compute_exercise_angle(landmarks, exercise_cfg["joints"], w, h)
        ia, ib, ic = exercise_cfg["joints"][0]
        a = landmark_xy(landmarks[ia], w, h)
        c = landmark_xy(landmarks[ic], w, h)
        draw_angle_overlay(frame, a, vertex, c, angle, exercise_cfg["angle_label"])
        counter = RepCounter(exercise_cfg["down_thresh"], exercise_cfg["up_thresh"],
                             exercise_cfg["down_label"], exercise_cfg["up_label"])
        counter.update(angle)
        frame = draw_hud(frame, exercise_cfg["name"], exercise_cfg["angle_label"],
                         angle, counter)
        print("检测到 {} 人，取第一人；{}: {:.1f}°".format(
            len(result.pose_landmarks), exercise_cfg["angle_label"], angle))
    else:
        print("未检测到姿态")

    out_path = args.output or os.path.join(BASE_DIR, "output", "annotated.jpg")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, frame)
    print("结果已保存: {}".format(out_path))

    if not args.no_show:
        cv2.imshow("运动次数统计", frame)
        cv2.waitKey(0)


def main():
    args = parse_args()
    exercise_cfg = EXERCISES[args.exercise]

    if not os.path.exists(args.model):
        raise SystemExit("找不到模型文件: {}（请先下载 pose_landmarker_lite.task）".format(args.model))

    source = args.source
    is_image = is_image_path(source)
    is_camera = source in ("0", "webcam", "camera")

    if is_image:
        detector = PoseDetector(args.model, running_mode=vision.RunningMode.IMAGE,
                                confidence=args.conf)
        try:
            run_image(detector, exercise_cfg, args)
        finally:
            detector.close()
        return

    # 视频 / 摄像头
    cap = cv2.VideoCapture(0 if is_camera else source)
    if not cap.isOpened():
        raise SystemExit("无法打开输入源: {}".format(source))

    detector = PoseDetector(args.model, running_mode=vision.RunningMode.VIDEO,
                            confidence=args.conf)
    try:
        run_stream(detector, exercise_cfg, cap, args, mirror=is_camera)
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
