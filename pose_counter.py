# -*- coding: utf-8 -*-
"""基于 MediaPipe Pose 的运动次数统计核心模块。

本模块在 Google MediaPipe 开源项目（BlazePose 人体姿态估计）的基础上，
封装了三个关键扩展能力：
    1. 关节角度计算（用于判断动作幅度）
    2. 基于「角度阈值 + 状态机」的动作次数统计（含滞回，避免抖动误判）
    3. 姿态骨架 / 关键角度的可视化绘制

只依赖 mediapipe / opencv-python / numpy。
"""

import math
import os

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

# BlazePose 33 个关键点的身体骨架连接关系（不含面部），共 35 条边。
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]

# 常用关键点索引（BlazePose 定义）
LANDMARK = {
    "左肩": 11, "右肩": 12,
    "左肘": 13, "右肘": 14,
    "左腕": 15, "右腕": 16,
    "左髋": 23, "右髋": 24,
    "左膝": 25, "右膝": 26,
    "左踝": 27, "右踝": 28,
}

# 颜色（BGR）
COLOR_SKELETON = (255, 209, 102)      # 浅蓝：骨架
COLOR_LANDMARK = (120, 255, 120)      # 绿：关键点
COLOR_HIGHLIGHT = (80, 120, 255)      # 橙：角度高亮
COLOR_TEXT = (255, 255, 255)          # 白：文字
COLOR_BG = (40, 40, 40)               # 深灰：文字底框


# ---------------------------------------------------------------------------
# 动作配置：每个动作定义「观测关节 + 角度阈值 + 状态文案」
# 状态机约定：角度大 = UP（起始/伸直位），角度小 = DOWN（动作低位）。
# ---------------------------------------------------------------------------
EXERCISES = {
    "pushup": {
        "name": "俯卧撑",
        "angle_label": "肘关节角度",
        "joints": [(11, 13, 15), (12, 14, 16)],   # (肩, 肘, 腕) 左右两侧
        "down_thresh": 100,                       # 角度 <= 100° 判为“下压”
        "up_thresh": 150,                         # 角度 >= 150° 判为“撑起”
        "down_label": "下压",
        "up_label": "撑起",
    },
    "squat": {
        "name": "深蹲",
        "angle_label": "膝关节角度",
        "joints": [(23, 25, 27), (24, 26, 28)],   # (髋, 膝, 踝) 左右两侧
        "down_thresh": 100,
        "up_thresh": 160,
        "down_label": "下蹲",
        "up_label": "站起",
    },
    "curl": {
        "name": "哑铃弯举",
        "angle_label": "肘关节角度",
        "joints": [(11, 13, 15), (12, 14, 16)],
        "down_thresh": 60,                        # 弯举到位：肘角收小
        "up_thresh": 150,                         # 手臂伸直：肘角打开
        "down_label": "弯举",
        "up_label": "放下",
    },
}


# ---------------------------------------------------------------------------
# 几何工具
# ---------------------------------------------------------------------------
def compute_angle(a, b, c):
    """计算以 b 为顶点的夹角（度）。

    a、b、c 为 (x, y) 像素坐标或归一化坐标，返回 [0, 180] 的角度。
    """
    a = np.array([a[0], a[1]], dtype=np.float32)
    b = np.array([b[0], b[1]], dtype=np.float32)
    c = np.array([c[0], c[1]], dtype=np.float32)
    ba = a - b
    bc = c - b
    norm = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm < 1e-6:
        return 0.0
    cos = np.dot(ba, bc) / norm
    cos = float(np.clip(cos, -1.0, 1.0))
    return math.degrees(math.acos(cos))


def landmark_xy(landmark, width, height):
    """把归一化关键点转为像素坐标 (x, y)。"""
    return int(round(landmark.x * width)), int(round(landmark.y * height))


# ---------------------------------------------------------------------------
# 次数统计状态机
# ---------------------------------------------------------------------------
class RepCounter:
    """基于角度阈值的动作次数统计器（带滞回区间，抗抖动）。

    状态机：UP --(角度<=down_thresh)--> DOWN --(角度>=up_thresh)--> UP，完成一次计数。
    """

    def __init__(self, down_thresh, up_thresh, down_label="DOWN", up_label="UP"):
        self.down_thresh = down_thresh
        self.up_thresh = up_thresh
        self.down_label = down_label
        self.up_label = up_label
        self.reps = 0
        self.stage = "UP"
        self.stage_label = up_label
        self.angle = None

    def update(self, angle):
        """输入当前角度，更新状态并返回累计次数。"""
        if self.angle is None:
            # 首帧只做状态初始化，不计数，避免起始姿势导致误判
            self.angle = angle
            self.stage = "UP" if angle >= self.up_thresh else "DOWN"
            self.stage_label = self.up_label if self.stage == "UP" else self.down_label
            return self.reps

        self.angle = angle
        if self.stage == "UP" and angle <= self.down_thresh:
            self.stage = "DOWN"
            self.stage_label = self.down_label
        elif self.stage == "DOWN" and angle >= self.up_thresh:
            self.stage = "UP"
            self.stage_label = self.up_label
            self.reps += 1
        return self.reps

    def reset(self):
        self.reps = 0
        self.stage = "UP"
        self.stage_label = self.up_label
        self.angle = None


# ---------------------------------------------------------------------------
# 姿态检测封装
# ---------------------------------------------------------------------------
class PoseDetector:
    """封装 MediaPipe PoseLandmarker（Tasks API）。

    running_mode 取值：
        vision.RunningMode.IMAGE  —— 处理单张图片，调用 detect()
        vision.RunningMode.VIDEO  —— 处理视频流，调用 detect_for_video()
    """

    def __init__(self, model_path, running_mode=vision.RunningMode.VIDEO,
                 num_poses=1, confidence=0.5):
        base = mp_python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base,
            running_mode=running_mode,
            num_poses=num_poses,
            min_pose_detection_confidence=confidence,
            min_pose_presence_confidence=confidence,
            min_tracking_confidence=confidence,
        )
        self._detector = vision.PoseLandmarker.create_from_options(options)
        self._mode = running_mode

    def detect_image(self, bgr_frame):
        """处理单帧 BGR 图像，返回 PoseLandmarkerResult。"""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return self._detector.detect(mp_image)

    def detect_video(self, bgr_frame, timestamp_ms):
        """处理视频帧（时间戳需单调递增），返回 PoseLandmarkerResult。"""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return self._detector.detect_for_video(mp_image, int(timestamp_ms))

    def close(self):
        self._detector.close()


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------
def draw_pose(frame, landmarks, width, height, highlight_indices=None):
    """在帧上绘制骨架、关键点，并高亮指定关键点。

    landmarks: 33 个 NormalizedLandmark 的列表。
    highlight_indices: 需要高亮的关键点索引集合（如角度观测关节）。
    """
    highlight_indices = highlight_indices or set()

    # 1) 骨架连线
    for a, b in POSE_CONNECTIONS:
        p1 = landmark_xy(landmarks[a], width, height)
        p2 = landmark_xy(landmarks[b], width, height)
        cv2.line(frame, p1, p2, COLOR_SKELETON, 2, cv2.LINE_AA)

    # 2) 关键点
    for i, lm in enumerate(landmarks):
        if lm.visibility < 0.3:
            continue
        x, y = landmark_xy(lm, width, height)
        if i in highlight_indices:
            cv2.circle(frame, (x, y), 8, COLOR_HIGHLIGHT, -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, (x, y), 4, COLOR_LANDMARK, -1, cv2.LINE_AA)

    return frame


# 中文字体候选路径（Windows；找不到时回退 PIL 默认字体，仅支持 ASCII）
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",    # 微软雅黑
    r"C:\Windows\Fonts\msyhbd.ttc",  # 微软雅黑粗体
    r"C:\Windows\Fonts\simhei.ttf",  # 黑体
    r"C:\Windows\Fonts\simsun.ttc",  # 宋体
]


def _get_font(size):
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _cv_to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _pil_to_cv(pil_img):
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _bgr_to_rgb(color):
    return (color[2], color[1], color[0])


def _draw_text_pil(bgr_img, text, pos, font_size, color_bgr, bg=COLOR_BG):
    """用 PIL 在 BGR 图像上就地绘制中文文本（带底框，保证可读）。"""
    pil = _cv_to_pil(bgr_img)
    draw = ImageDraw.Draw(pil)
    font = _get_font(font_size)
    x, y = pos
    bbox = draw.textbbox((x, y), text, font=font)
    draw.rectangle([bbox[0] - 6, bbox[1] - 4, bbox[2] + 6, bbox[3] + 4],
                   fill=_bgr_to_rgb(bg))
    draw.text((x, y), text, font=font, fill=_bgr_to_rgb(color_bgr))
    bgr_img[:] = _pil_to_cv(pil)
    return bgr_img


def draw_angle_overlay(frame, a, b, c, angle, label):
    """高亮显示一个角度：顶点 b 连接 a、c 两条边，并标注角度值（中文）。"""
    cv2.line(frame, b, a, COLOR_HIGHLIGHT, 4, cv2.LINE_AA)
    cv2.line(frame, b, c, COLOR_HIGHLIGHT, 4, cv2.LINE_AA)
    cv2.circle(frame, b, 8, COLOR_HIGHLIGHT, -1, cv2.LINE_AA)
    _draw_text_pil(frame, "{}: {:.0f}°".format(label, angle),
                   (b[0] + 12, b[1] - 34), 22, COLOR_TEXT)
    return frame


def draw_hud(frame, exercise_name, angle_label, angle, counter, fps=None):
    """绘制信息面板（PIL 中文渲染）：动作名、角度、阶段、次数、帧率。"""
    h, w = frame.shape[:2]
    panel_pil = Image.new("RGB", (w, 150), (35, 35, 35))
    draw = ImageDraw.Draw(panel_pil)

    draw.text((15, 28), "动作: {}".format(exercise_name),
              font=_get_font(26), fill=(255, 255, 255))
    if angle is not None:
        draw.text((15, 98), "{}: {:.0f}°".format(angle_label, angle),
                  font=_get_font(26), fill=(255, 255, 255))

    stage_color = (0, 220, 255) if counter.stage == "DOWN" else (120, 255, 120)
    draw.text((340, 28), "阶段: {}".format(counter.stage_label),
              font=_get_font(26), fill=stage_color)
    draw.text((340, 92), "次数: {}".format(counter.reps),
              font=_get_font(46), fill=(0, 255, 255))

    if fps is not None:
        draw.text((w - 170, 30), "FPS: {:.1f}".format(fps),
                  font=_get_font(22), fill=(255, 255, 255))

    panel = _pil_to_cv(panel_pil)
    return np.vstack([frame, panel])
