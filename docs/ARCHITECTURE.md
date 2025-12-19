# 系统架构文档

本文档详细描述了 PiMCHIP-S300 多模态目标追踪系统的架构设计、核心算法参数及数据结构。

---

## 🏗️ 六层流水线架构

### 架构总览

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                        VIDEO INPUT (30 FPS, 640×480)                             │
└──────────────────────────────────────────────────────────────────────────────────┘
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
┌─────────────────────────────────┐       ┌─────────────────────────────────┐
│   LAYER 1A: 人脸检测            │       │   LAYER 1B: 人体检测            │
│   UltraFace (320×240)           │       │   YOLO-FastestV2 (352×352)      │
└───────────────┬─────────────────┘       └───────────────┬─────────────────┘
                │                                         │
                ▼                                         ▼
┌─────────────────────────────────┐       ┌─────────────────────────────────┐
│   LAYER 2A: 人脸质量评估        │       │   LAYER 2B: 人体质量评估        │
│   q_f = 0.35×geo + 0.35×clr     │       │   q_b = 0.25×area + 0.40×comp   │
│         + 0.30×occ              │       │         + 0.20×blur + 0.15×ar   │
└───────────────┬─────────────────┘       └───────────────┬─────────────────┘
                │                                         │
                ▼                                         ▼
┌─────────────────────────────────┐       ┌─────────────────────────────────┐
│   LAYER 3A: 人脸特征            │       │   LAYER 3B: 人体特征            │
│   MobileFaceNet (128-d)         │       │   OSNet-x0.25 (256-d)           │
│   每2帧执行                      │       │   + 颜色直方图 (48-d)           │
└───────────────┬─────────────────┘       │   + LBP纹理 (16-d)              │
                │                         │   + 几何特征 (8-d)              │
                │                         │   每2帧执行                      │
                │                         └───────────────┬─────────────────┘
                │                                         │
                └─────────────────┬───────────────────────┘
                                  ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│   LAYER 4: 轨迹预测层                                                            │
│   Kalman Filter: State = [u, v, s, r, u̇, v̇, ṡ]                                  │
│   Mahalanobis Gating: threshold = 9.488 (χ² 95%, df=4)                           │
└──────────────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│   LAYER 5: 三级级联匹配                                                          │
│   Level 1: 高置信人脸匹配 → Level 2: 多特征联合匹配 → Level 3: 宽松匹配          │
└──────────────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│   LAYER 6: 轨迹管理层                                                            │
│   Track State Machine | Appearance Gallery | Lost Recovery                       │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### 模块职责

| 层级    | 模块     | 路径                            | 职责                            |
| ------- | -------- | ------------------------------- | ------------------------------- |
| Layer 1 | 人脸检测 | `src/detector/face_detector.py` | UltraFace 推理，输出人脸框      |
| Layer 1 | 人体检测 | `src/detector/body_detector.py` | YOLO-FastestV2 推理，输出人体框 |
| Layer 2 | 人脸质量 | `src/quality/face_quality.py`   | 计算 q_face 质量分数            |
| Layer 2 | 人体质量 | `src/quality/body_quality.py`   | 计算 q_body 质量分数            |
| Layer 3 | 人脸特征 | `src/feature/face_encoder.py`   | MobileFaceNet 128-d 向量        |
| Layer 3 | 人体特征 | `src/feature/body_encoder.py`   | OSNet-x0.25 256-d 向量          |
| Layer 3 | 传统特征 | `src/feature/traditional.py`    | 颜色直方图、LBP、几何特征       |
| Layer 4 | Kalman   | `src/tracking/kalman.py`        | 状态预测与更新                  |
| Layer 5 | 级联匹配 | `src/tracking/matching.py`      | 三级级联匹配算法                |
| Layer 6 | 轨迹管理 | `src/tracking/manager.py`       | ID 分配、丢失恢复               |
| 主入口  | 追踪器   | `src/tracker.py`                | 主处理循环                      |

---

## 📐 关键算法参数

### 1. 质量评分权重

```python
# 人脸质量 (Layer 2A)
q_face = 0.35 * q_geometry + 0.35 * q_clarity + 0.30 * q_occlusion

# 人体质量 (Layer 2B)
q_body = 0.25 * q_area_ratio + 0.40 * q_completeness + 0.20 * q_blur + 0.15 * q_aspect_ratio
```

### 2. 质量驱动的自适应权重

```python
def adaptive_feature_weights(face_quality: float, body_quality: float, velocity: float) -> dict:
    """
    根据质量分数动态调整特征融合权重。
    
    Returns:
        dict: {'face': w_f, 'reid': w_r, 'motion': w_m}
    """
    if face_quality >= 0.8:
        # 高质量人脸：强化人脸特征权重
        return {'face': 0.55, 'reid': 0.30, 'motion': 0.15}
    elif face_quality < 0.5 and body_quality >= 0.7:
        # 人脸不可用，人体清晰：强化 ReID
        return {'face': 0.15, 'reid': 0.55, 'motion': 0.30}
    elif velocity > VELOCITY_THRESHOLD:
        # 快速运动：强化运动预测
        return {'face': 0.20, 'reid': 0.30, 'motion': 0.50}
    else:
        # 默认权重
        return {'face': 0.35, 'reid': 0.40, 'motion': 0.25}
```

### 3. 三级级联匹配 (Layer 5)

```python
# Level 1: 高置信人脸匹配
MIN_FACE_QUALITY = 0.7
FACE_COSINE_DISTANCE_THRESHOLD = 0.30  # 即 1-similarity

# Level 2: 多特征联合匹配
# 代价矩阵: C = w_face × d_face + w_reid × d_reid + w_motion × d_motion
LEVEL2_COST_THRESHOLD = 0.50

# Level 3: 宽松匹配
# 阈值放宽，需连续 5 帧确认
LEVEL3_COST_THRESHOLD = 0.70
TENTATIVE_CONFIRM_FRAMES = 5
CONFIDENCE_THRESHOLD = 0.65
```

### 4. Kalman 状态

```python
# 状态向量 [中心x, 中心y, 面积, 宽高比, dx, dy, ds]
state = [u, v, s, r, u_dot, v_dot, s_dot]

# 马氏距离门控阈值 (χ² 95%, df=4)
GATING_THRESHOLD = 9.488

# 备选阈值
GATING_THRESHOLD_99 = 13.277  # 99% confidence
```

### 5. 轨迹管理参数 (Layer 6)

```python
# 外观库配置
FACE_GALLERY_SIZE = 8      # 人脸 embedding 数量
BODY_GALLERY_SIZE = 15     # 人体 embedding 数量
EMA_ALPHA = 0.85           # 外观更新平滑系数
FACE_UPDATE_QUALITY = 0.75 # 人脸质量门控更新阈值
BODY_UPDATE_QUALITY = 0.60 # 人体质量门控更新阈值

# 丢失处理
SHORT_TERM_LOST_FRAMES = 15  # Kalman 预测维持
LONG_TERM_LOST_FRAMES = 30   # 触发全局 ReID / 删除
REID_RECOVERY_THRESHOLD = 0.5  # ReID恢复最低相似度
```

### 6. 骨架模块启用条件

```python
def should_enable_pose(tracks: List, detections: List) -> bool:
    """
    触发条件（满足任一）:
    1. 检测框 IoU > 0.5 的目标对数 ≥ 2
    2. 任一轨迹连续 3 帧置信度 < 0.5
    3. 新目标进入且与现有轨迹 IoU > 0.4
    """
    overlap_pairs = count_high_iou_pairs(detections, threshold=0.5)
    low_conf_tracks = count_low_confidence_tracks(tracks, threshold=0.5, frames=3)
    new_target_overlap = check_new_target_overlap(tracks, detections, threshold=0.4)
    
    return overlap_pairs >= 2 or low_conf_tracks > 0 or new_target_overlap
```

---

## 📂 数据结构定义

### Detection (检测结果)

```python
@dataclass
class Detection:
    """单次检测结果"""
    # 人体
    body_bbox: np.ndarray           # [x1, y1, x2, y2]
    body_crop: np.ndarray           # RGB image
    body_quality: float = 0.0
    body_embedding: Optional[np.ndarray] = None  # 256-d
    
    # 人脸 (可选)
    face_bbox: Optional[np.ndarray] = None
    face_crop: Optional[np.ndarray] = None
    face_quality: float = 0.0
    face_embedding: Optional[np.ndarray] = None  # 128-d
    
    # 传统特征
    color_feat: Optional[np.ndarray] = None      # 48-d
    lbp_feat: Optional[np.ndarray] = None        # 16-d
    geo_feat: Optional[np.ndarray] = None        # 8-d
    
    # 融合特征
    fused_feature: Optional[np.ndarray] = None
```

### Track (轨迹对象)

```python
@dataclass
class Track:
    """轨迹对象"""
    track_id: int
    state: TrackState = TrackState.TENTATIVE
    
    # 计数器
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    consecutive_hits: int = 1
    
    # 几何
    last_bbox: np.ndarray = None
    kalman: 'KalmanTracker' = None
    
    # 外观特征 (平滑后)
    face_feature: Optional[np.ndarray] = None
    body_feature: Optional[np.ndarray] = None
    
    # 特征库
    face_gallery: List[np.ndarray]  # max 8
    body_gallery: List[np.ndarray]  # max 15
```

### TrackState (状态枚举)

```python
class TrackState(Enum):
    TENTATIVE = 1   # 待确认
    CONFIRMED = 2   # 已确认
    LOST = 3        # 丢失
    DELETED = 4     # 已删除
```

---

## 🎮 交互控制层

### 架构总览

交互控制层独立于核心追踪流水线，通过事件驱动方式控制追踪系统的启停。

```
┌─────────────────────────────────────────────────────────────┐
│                    INTERACTION CONTROLLER                    │
├─────────────────────────────────────────────────────────────┤
│                           ↓                                 │
│    ┌──────────────────────────────────────────────┐        │
│    │              GestureController               │        │
│    │  ┌─────────────┐    ┌──────────────────┐    │        │
│    │  │ Palm        │ →  │ Gesture          │    │        │
│    │  │ Detection   │    │ Classifier       │    │        │
│    │  │ (192×192)   │    │ (21×3 keypoints) │    │        │
│    │  └─────────────┘    └──────────────────┘    │        │
│    │  Open Palm → START | Closed Fist → STOP     │        │
│    └──────────────────────────────────────────────┘        │
│                           ↓                                 │
│    ┌──────────────────────────────────────────────┐        │
│    │               VoiceController                │        │
│    │  ┌─────────────┐    ┌──────────────────┐    │        │
│    │  │ MFCC        │ →  │ DS-CNN Small     │    │        │
│    │  │ Extraction  │    │ KWS (49×10)      │    │        │
│    │  └─────────────┘    └──────────────────┘    │        │
│    │  "go/start" → START | "stop" → STOP         │        │
│    └──────────────────────────────────────────────┘        │
│                           ↓                                 │
│    ┌──────────────────────────────────────────────┐        │
│    │           InteractionController              │        │
│    │  融合手势+语音事件，输出统一控制命令          │        │
│    │  → START_TRACKING / STOP_TRACKING            │        │
│    └──────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │       MultiModalTracker       │
              │       (主追踪流水线)          │
              └───────────────────────────────┘
```

### 模块职责

| 模块       | 路径                            | 职责                            |
| ---------- | ------------------------------- | ------------------------------- |
| 手掌检测   | `src/gesture/palm_detector.py`  | MediaPipe Palm 检测，输出手部框 |
| 手势分类   | `src/gesture/classifier.py`     | 基于关键点的手势分类 (5类)      |
| 手势控制器 | `src/gesture/controller.py`     | 手势 → 控制命令映射             |
| 音频特征   | `src/audio/mfcc.py`             | MFCC 特征提取 (49×10)           |
| 关键词识别 | `src/audio/kws.py`              | DS-CNN Small KWS 推理           |
| 语音控制器 | `src/audio/controller.py`       | 语音命令 → 控制命令映射         |
| 交互控制器 | `src/interaction/controller.py` | 融合手势+语音，输出统一控制命令 |

### 交互控制参数

```python
# 手势控制参数
PALM_DETECTION_THRESHOLD = 0.6   # 手掌检测置信度阈值
GESTURE_CONFIDENCE_THRESHOLD = 0.7  # 手势分类置信度阈值
GESTURE_HOLD_FRAMES = 5          # 手势确认帧数

# 语音控制参数
KWS_CONFIDENCE_THRESHOLD = 0.8   # KWS 置信度阈值
AUDIO_SAMPLE_RATE = 16000        # 采样率 16kHz
AUDIO_WINDOW_SIZE = 1000         # 1秒窗口 (16000 samples)

# 交互融合参数
COMMAND_COOLDOWN_MS = 2000       # 命令冷却时间 (防抖)
```

### 支持的手势和语音命令

| 模态 | 输入               | 输出命令       |
| ---- | ------------------ | -------------- |
| 手势 | Open Palm (张开手) | START_TRACKING |
| 手势 | Closed Fist (握拳) | STOP_TRACKING  |
| 语音 | "go" / "start"     | START_TRACKING |
| 语音 | "stop"             | STOP_TRACKING  |

### InteractionEvent (交互事件)

```python
@dataclass
class InteractionEvent:
    """交互控制事件"""
    command: InteractionCommand  # START_TRACKING / STOP_TRACKING
    source: str                  # "gesture" / "voice"
    confidence: float            # 置信度
    timestamp: float             # 时间戳

class InteractionCommand(Enum):
    START_TRACKING = 1
    STOP_TRACKING = 2
    NONE = 0
```

---

## 🎤 音频前端处理层 (3A + 自定义 KWS)

### 架构总览

音频前端处理层为语音控制提供高质量的预处理，支持噪声环境下的语音命令识别。

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                           AUDIO FRONTEND PIPELINE                                    │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│   麦克风输入 (16kHz, 16bit, Mono)                                                    │
│       │                                                                              │
│       ▼                                                                              │
│   ┌─────────────────────────────────────────────────────────────────┐               │
│   │                    STAGE 1: 回声消除 (AEC)                      │               │
│   │   ┌─────────────┐         ┌─────────────┐                       │               │
│   │   │  扬声器     │ ──────► │  WebRTC     │                       │               │
│   │   │  参考信号   │         │  AEC        │                       │               │
│   │   └─────────────┘         └─────────────┘                       │               │
│   │                                  │                              │               │
│   │   如无扬声器输出，此阶段跳过       │                              │               │
│   └──────────────────────────────────┼──────────────────────────────┘               │
│                                      ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────┐               │
│   │                    STAGE 2: 噪声抑制 (NS)                       │               │
│   │   ┌───────────────────────────────────────────────────────┐     │               │
│   │   │                    DTLN 双模型                        │     │               │
│   │   │   ┌──────────┐        ┌──────────┐                    │     │               │
│   │   │   │ model_1  │ ────── │ model_2  │                    │     │               │
│   │   │   │ (LSTM)   │  state │ (LSTM)   │                    │     │               │
│   │   │   └──────────┘        └──────────┘                    │     │               │
│   │   │   时域特征编码           频域细化                       │     │               │
│   │   └───────────────────────────────────────────────────────┘     │               │
│   │   帧长: 32ms | 帧移: 8ms | SNR 提升 >5dB                        │               │
│   └──────────────────────────────────────────────────────────────────┘               │
│                                      ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────┐               │
│   │                    STAGE 3: 自动增益控制 (AGC)                  │               │
│   │   ┌─────────────┐                                               │               │
│   │   │  WebRTC     │                                               │               │
│   │   │  AGC        │                                               │               │
│   │   └─────────────┘                                               │               │
│   │   归一化音量，目标电平: -3 dBFS                                  │               │
│   └──────────────────────────────────────────────────────────────────┘               │
│                                      ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────┐               │
│   │                    STAGE 4: 语音活动检测 (VAD)                  │               │
│   │   ┌─────────────┐                                               │               │
│   │   │  Silero     │   → speech_prob ∈ [0, 1]                      │               │
│   │   │  VAD        │                                               │               │
│   │   └─────────────┘                                               │               │
│   │   阈值: 0.5 | 最小语音时长: 250ms                                │               │
│   └──────────────────────────────────────────────────────────────────┘               │
│                                      │                                              │
│                          ┌───────────┴───────────┐                                  │
│                          │ VAD == True?           │                                  │
│                          │ 检测到语音活动         │                                  │
│                          └───────────┬───────────┘                                  │
│                                      │ Yes                                          │
│                                      ▼                                              │
│   ┌─────────────────────────────────────────────────────────────────┐               │
│   │                    STAGE 5: 命令词识别 (KWS)                    │               │
│   │                                                                  │               │
│   │   ┌─────────────────────────────┐ ┌─────────────────────────────┐│               │
│   │   │    固定命令词 KWS           │ │     自定义命令词 KWS        ││               │
│   │   │   ┌─────────────┐           │ │   ┌─────────────┐           ││               │
│   │   │   │  DS-CNN     │           │ │   │ openWakeWord│           ││               │
│   │   │   │  Small      │           │ │   │             │           ││               │
│   │   │   └─────────────┘           │ │   └─────────────┘           ││               │
│   │   │   12类命令 (Google SC)      │ │   用户自定义命令词          ││               │
│   │   │   go/start/stop/yes/no...   │ │   开始/停止/选择/切换...    ││               │
│   │   └─────────────────────────────┘ └─────────────────────────────┘│               │
│   │                                                                  │               │
│   │   命令词融合: 固定命令 优先级 > 自定义命令                       │               │
│   └──────────────────────────────────────────────────────────────────┘               │
│                                      │                                              │
│                                      ▼                                              │
│                          ┌─────────────────────┐                                    │
│                          │ 控制命令输出        │                                    │
│                          │ start/stop/select   │                                    │
│                          └─────────────────────┘                                    │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

### 模块职责

| 模块       | 路径                          | 职责                           |
| ---------- | ----------------------------- | ------------------------------ |
| 回声消除   | `src/audio/aec.py`            | WebRTC AEC，消除扬声器回声     |
| 噪声抑制   | `src/audio/noise_suppress.py` | DTLN 神经网络噪声抑制          |
| 增益控制   | `src/audio/agc.py`            | WebRTC AGC，自动增益调整       |
| 语音检测   | `src/audio/vad.py`            | Silero VAD，语音活动检测       |
| 音频前端   | `src/audio/audio_frontend.py` | 3A 流水线封装                  |
| 固定 KWS   | `src/audio/kws.py`            | DS-CNN Small，固定命令词识别   |
| 自定义 KWS | `src/audio/custom_kws.py`     | openWakeWord，用户自定义命令词 |
| 语音控制器 | `src/audio/controller.py`     | 语音命令 → 控制命令映射        |

### 音频前端参数

```python
# 音频基础参数
AUDIO_SAMPLE_RATE = 16000        # 采样率 16kHz
AUDIO_FRAME_SIZE = 512           # 帧长 512 samples (32ms @ 16kHz)
AUDIO_HOP_SIZE = 128             # 帧移 128 samples (8ms @ 16kHz)
AUDIO_CHANNELS = 1               # 单声道
AUDIO_BIT_DEPTH = 16             # 16位

# DTLN 噪声抑制参数
DTLN_MODEL_1_PATH = "models/dtln_model_1.onnx"
DTLN_MODEL_2_PATH = "models/dtln_model_2.onnx"
DTLN_HIDDEN_SIZE = 128           # LSTM 隐藏层大小

# Silero VAD 参数
VAD_THRESHOLD = 0.5              # 语音检测阈值
VAD_MIN_SPEECH_DURATION = 0.25   # 最小语音时长 (秒)
VAD_MIN_SILENCE_DURATION = 0.1   # 最小静音时长 (秒)

# WebRTC APM 参数
AEC_ENABLED = True               # 启用回声消除
AGC_TARGET_LEVEL = -3            # 目标电平 (dBFS)
AGC_COMPRESSION_GAIN = 9         # 压缩增益 (dB)
```

### 自定义命令词配置

```python
# 自定义 KWS 参数
CUSTOM_KWS_THRESHOLD = 0.7       # 自定义命令词阈值
CUSTOM_KWS_FRAME_SIZE = 80       # 帧长 80ms

# 命令词映射 (支持多语言别名)
CUSTOM_COMMANDS = {
    "models/kws_start.onnx": {
        "command": "start",
        "aliases": ["kai_shi", "开始", "開始"],
        "threshold": 0.7
    },
    "models/kws_stop.onnx": {
        "command": "stop",
        "aliases": ["ting_zhi", "停止", "停"],
        "threshold": 0.7
    },
    "models/kws_select.onnx": {
        "command": "select",
        "aliases": ["xuan_ze", "选择", "選擇"],
        "threshold": 0.75
    },
    "models/kws_switch.onnx": {
        "command": "switch",
        "aliases": ["qie_huan", "切换", "切換"],
        "threshold": 0.75
    }
}
```

### 自定义命令词训练流程

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    自定义命令词训练流程                                  │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   STEP 1: 准备训练数据                                                   │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │  正样本: 目标命令词录音 (≥50条, 多说话人, 多环境)               │   │
│   │  负样本: 背景噪声、其他语音、相似但不同的词                      │   │
│   │  比例建议: 正:负 = 1:5 ~ 1:10                                    │   │
│   └──────────────────────────────────────────────────────────────────┘   │
│                              │                                           │
│                              ▼                                           │
│   STEP 2: 数据增强 (可选)                                                │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │  TTS 合成: 使用 TTS 生成多种声音的命令词                         │   │
│   │  噪声叠加: 添加各种背景噪声增强鲁棒性                            │   │
│   │  速度变换: 0.9x ~ 1.1x 模拟不同语速                              │   │
│   └──────────────────────────────────────────────────────────────────┘   │
│                              │                                           │
│                              ▼                                           │
│   STEP 3: 模型训练                                                       │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │  方案 A: openWakeWord 训练 (推荐)                                │   │
│   │    from openwakeword.train import train_model                    │   │
│   │    train_model(positive="data/pos/", negative="data/neg/",       │   │
│   │                output="models/custom.onnx")                       │   │
│   │                                                                   │   │
│   │  方案 B: Mycroft Precise 训练                                    │   │
│   │    precise-train -e 100 custom.net data/                         │   │
│   │    precise-convert custom.net                                    │   │
│   │                                                                   │   │
│   │  方案 C: DS-CNN 重训练                                           │   │
│   │    python train.py --model ds-cnn-s --data data/ --epochs 100    │   │
│   └──────────────────────────────────────────────────────────────────┘   │
│                              │                                           │
│                              ▼                                           │
│   STEP 4: 模型验证与部署                                                 │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │  测试集评估: FRR (False Rejection Rate) < 5%                     │   │
│   │              FAR (False Acceptance Rate) < 1%                    │   │
│   │  部署: 将 ONNX 模型放入 models/ 目录                             │   │
│   │  配置: 更新 config/audio.yaml 中的命令词映射                     │   │
│   └──────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
```

### AudioFrontendOutput (音频前端输出)

```python
@dataclass
class AudioFrontendOutput:
    """音频前端处理输出"""
    processed_audio: np.ndarray      # 处理后的音频
    is_speech: bool                  # 是否检测到语音
    speech_probability: float        # 语音概率 [0, 1]
    snr_improvement: float           # SNR 提升 (dB)
    processing_latency_ms: float     # 处理延迟 (ms)
```

### CustomKWSResult (自定义命令词结果)

```python
@dataclass
class CustomKWSResult:
    """自定义命令词识别结果"""
    command: Optional[str]           # 识别到的命令 (None 表示无命令)
    confidence: float                # 置信度 [0, 1]
    model_source: str                # 来源模型 ("ds_cnn" / "openwakeword")
    raw_keyword: str                 # 原始关键词 (如 "kai_shi")
    timestamp: float                 # 时间戳
```
