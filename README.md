# 运动次数统计系统（Pose Rep Counter）

基于 [Google MediaPipe](https://github.com/google-ai-edge/mediapipe) 开源项目（BlazePose 人体姿态估计）开发的一个小型计算机视觉应用：**通过摄像头/视频实时识别人体姿态，自动统计健身动作次数**。

支持 **俯卧撑、深蹲、哑铃弯举** 三类动作，采用「关节角度 + 状态机」进行次数统计，并叠加实时可视化（骨架、关键角度、阶段、次数、FPS）。

## 功能特性

- ✅ 基于 MediaPipe Pose 的 33 点人体关键点检测（本地离线，无需 GPU）
- ✅ 关节角度计算（俯卧撑/弯举看肘关节，深蹲看膝关节）
- ✅ 带滞回的状态机计数，避免临界抖动造成的重复/漏计
- ✅ 三种动作可切换，阈值集中配置、便于扩展
- ✅ 实时可视化：骨架连线、关键点、角度高亮、信息面板（中文）
- ✅ 支持摄像头、本地视频、单张图片三种输入
- ✅ 支持将处理结果保存为图片/视频
- ✅ 计数逻辑单元测试（10 项全部通过）

## 演示

| 单张图片检测 | 视频流处理 |
|---|---|
| ![单图检测](output/demo_pushup.jpg) | ![视频流](output/demo_video_frame.jpg) |

> 说明：示例图片/视频仅用于验证「检测 → 角度 → 可视化」全链路。实际统计请在摄像头前做动作，或传入真实运动视频。

## 环境要求

- Windows（本项目开发与测试环境）
- Python 3.10 ~ 3.12（64 位）
- 无需独立显卡，CPU 即可实时运行

> ⚠️ 注意：MediaPipe 的 C++ 后端在 Windows 上**无法打开含中文的路径**（如 `OneDrive\文档\...`）。请务必将项目放在**纯英文路径**下运行。

## 安装

```bash
# 1. 创建并激活虚拟环境
python -m venv .venv
.venv\Scripts\activate        # Windows

# 2. 安装依赖
pip install -r requirements.txt

# 3. 确认姿态模型文件存在（本项目已内置，也可重新下载）
python download_model.py
```

`models/pose_landmarker_lite.task` 为 MediaPipe 官方姿态模型，来源：
<https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task>

## 使用方法

```bash
# 摄像头实时统计（默认俯卧撑）
python main.py --exercise pushup

# 深蹲 / 弯举
python main.py --exercise squat
python main.py --exercise curl

# 处理本地视频并保存结果
python main.py --exercise squat --source data/xxx.mp4 --output output/result.mp4

# 处理单张图片并保存标注结果
python main.py --exercise pushup --source data/xxx.jpg --output output/result.jpg

# 无窗口环境（只保存不显示）
python main.py --exercise pushup --source 0 --output output/demo.mp4 --no-show
```

### 运行中快捷键（显示窗口时）

- `q` 退出
- `r` 重置计数

### 主要参数

| 参数 | 说明 | 默认值 |
|---|---|---|
| `--exercise` | 动作类型 `pushup` / `squat` / `curl` | `pushup` |
| `--source` | `0`/`webcam` 表示摄像头，否则为图片/视频路径 | `0` |
| `--model` | 姿态模型 `.task` 路径 | `models/pose_landmarker_lite.task` |
| `--output` | 结果保存路径（图片或视频） | 无 |
| `--no-show` | 不弹窗显示 | 关闭 |
| `--conf` | 检测置信度阈值 | `0.4` |
| `--max-frames` | 最多处理帧数（0=不限） | `0` |

## 核心原理

1. **姿态检测**：MediaPipe PoseLandmarker 输出人体 33 个关键点（归一化坐标）。
2. **角度计算**：取动作对应的三个关键点，计算中间关节的夹角：
   - 俯卧撑 / 弯举：`(肩, 肘, 腕)` 的肘关节角度
   - 深蹲：`(髋, 膝, 踝)` 的膝关节角度
3. **次数统计（状态机）**：

   ```
   UP（伸直/起始） --角度<=down_thresh--> DOWN（动作低位）
   DOWN             --角度>=up_thresh--> UP（计数 +1）
   ```

   上下阈值之间设置滞回区间，避免角度在临界点抖动导致误计。

## 项目结构

```
pose-rep-counter/
├── main.py                  # 命令行入口（摄像头/视频/图片）
├── pose_counter.py          # 核心模块：角度计算、状态机、检测封装、可视化
├── test_counter.py          # 计数逻辑单元测试
├── download_model.py        # 模型下载脚本
├── requirements.txt         # 依赖清单
├── models/                  # 姿态模型（.task）
├── data/                    # 测试图片/视频
├── output/                  # 运行结果（演示图/视频）
├── 实验报告.md               # 实验报告（Markdown，GitHub 在线可读）
└── 实验报告.docx             # 实验报告（Word 版，课程提交用）
```

## 测试

```bash
python -m unittest test_counter -v
```

## 致谢

- [MediaPipe](https://github.com/google-ai-edge/mediapipe)（Apache-2.0）—— 人体姿态估计模型 BlazePose
- [OpenCV](https://opencv.org/)（Apache-2.0）—— 图像读写与绘制
