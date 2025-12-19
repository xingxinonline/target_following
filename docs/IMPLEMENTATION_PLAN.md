# 实施计划文档

本文档定义 PiMCHIP-S300 多模态目标追踪系统的分阶段实施计划、里程碑和验收标准。

---

## 📋 文档信息

| 项目 | 内容                     |
| ---- | ------------------------ |
| 版本 | v1.0                     |
| 状态 | 草稿                     |
| 作者 | Claude 4.5 Opus (架构师) |
| 日期 | 2025-12-19               |

---

## 🎯 总体目标

**目标**：在 PC 环境完成多模态目标追踪系统的原型验证，准确率最大化。

**约束**：
- 代码必须符合嵌入式约束（内存 ≤20MB，延迟 ≤50ms）
- 架构必须可移植到 PiMCHIP-S300

---

## 📅 分阶段计划

### 阶段概览

| 阶段 | 名称     | 目标                 | 预估工时 |
| ---- | -------- | -------------------- | -------- |
| P0   | 基础设施 | 项目骨架、配置、日志 | 0.5 天   |
| P1   | 感知层   | 检测 + 质量评估      | 1 天     |
| P2   | 特征层   | 深度特征 + 传统特征  | 1 天     |
| P3   | 追踪核心 | Kalman + 匹配 + 管理 | 1.5 天   |
| P4   | 系统集成 | 主循环 + Demo        | 0.5 天   |
| P5   | 交互控制 | 手势识别 + 语音命令  | 1 天     |
| P6   | 优化调参 | 性能优化 + 参数调优  | 1 天     |

---

## 📦 P0: 基础设施 (0.5天)

### 任务清单

| ID   | 任务         | 输出                         | 验收标准       | 优先级 |
| ---- | ------------ | ---------------------------- | -------------- | ------ |
| P0-1 | 创建目录结构 | `src/` 完整目录树            | 目录存在       | P0     |
| P0-2 | 初始化包管理 | `pyproject.toml`             | `uv sync` 成功 | P0     |
| P0-3 | 配置文件     | `config/default.yaml`        | 可加载         | P0     |
| P0-4 | 日志模块     | `src/utils/logger.py`        | 日志输出正常   | P0     |
| P0-5 | 数据结构定义 | `src/core/types.py`          | 类型检查通过   | P0     |
| P0-6 | 模型下载脚本 | `scripts/download_models.sh` | 模型下载成功   | P1     |

### 目录结构

```
src/
├── __init__.py
├── tracker.py              # 主入口
├── core/
│   ├── __init__.py
│   └── types.py            # Detection, Track 数据结构
├── detector/
│   ├── __init__.py
│   ├── base.py             # 检测器基类
│   ├── face_detector.py    # 人脸检测
│   └── body_detector.py    # 人体检测
├── quality/
│   ├── __init__.py
│   ├── face_quality.py     # 人脸质量评估
│   └── body_quality.py     # 人体质量评估
├── feature/
│   ├── __init__.py
│   ├── face_encoder.py     # 人脸特征
│   ├── body_encoder.py     # 人体特征
│   └── traditional.py      # 传统特征
├── tracking/
│   ├── __init__.py
│   ├── kalman.py           # Kalman 滤波器
│   ├── matching.py         # 级联匹配
│   └── manager.py          # 轨迹管理
└── utils/
    ├── __init__.py
    ├── logger.py           # 日志工具
    ├── config.py           # 配置加载
    └── buffer.py           # 缓冲区管理
```

### 验收方式

```bash
# P0 验收命令
uv sync
uv run python -c "from src.utils.logger import get_logger; get_logger('test').info('OK')"
uv run python -c "from src.core.types import Detection, Track; print('Types OK')"
```

---

## 🔍 P1: 感知层 (1天)

### 任务清单

| ID   | 任务                | 输出                 | 验收标准     | 量化指标     |
| ---- | ------------------- | -------------------- | ------------ | ------------ |
| P1-1 | 检测器基类          | `detector/base.py`   | 接口定义完整 | -            |
| P1-2 | 人脸检测 Mock       | `face_detector.py`   | 返回模拟结果 | 输出格式正确 |
| P1-3 | 人体检测 Mock       | `body_detector.py`   | 返回模拟结果 | 输出格式正确 |
| P1-4 | 人脸质量评估        | `face_quality.py`    | 单测通过     | q ∈ [0,1]    |
| P1-5 | 人体质量评估        | `body_quality.py`    | 单测通过     | q ∈ [0,1]    |
| P1-6 | UltraFace 集成      | 替换 Mock 为真实模型 | 推理成功     | 延迟 <15ms   |
| P1-7 | YOLO-FastestV2 集成 | 替换 Mock 为真实模型 | 推理成功     | 延迟 <20ms   |

### 关键接口

```python
# 检测器接口
class BaseDetector(ABC):
    def detect(self, image: np.ndarray) -> List[Detection]:
        """返回检测结果列表"""
        pass

# 质量评估接口
def compute_face_quality(
    image: np.ndarray, 
    bbox: np.ndarray
) -> float:
    """返回质量分数 [0, 1]"""
    pass
```

### 验收方式

```bash
# P1 验收
uv run pytest tests/test_detector.py -v
uv run pytest tests/test_quality.py -v
uv run python demo/test_detection.py --input test.jpg
```

---

## 🧬 P2: 特征层 (1天)

### 任务清单

| ID   | 任务               | 输出               | 验收标准        | 量化指标    |
| ---- | ------------------ | ------------------ | --------------- | ----------- |
| P2-1 | 人脸特征 Mock      | `face_encoder.py`  | 返回 128-d 向量 | L2 归一化   |
| P2-2 | 人体特征 Mock      | `body_encoder.py`  | 返回 256-d 向量 | L2 归一化   |
| P2-3 | 颜色直方图         | `traditional.py`   | 返回 48-d 向量  | HSV 16 bins |
| P2-4 | LBP 纹理           | `traditional.py`   | 返回 16-d 向量  | uniform LBP |
| P2-5 | 几何特征           | `traditional.py`   | 返回 8-d 向量   | 归一化坐标  |
| P2-6 | MobileFaceNet 集成 | 替换 Mock          | 推理成功        | 延迟 <10ms  |
| P2-7 | OSNet-x0.25 集成   | 替换 Mock          | 推理成功        | 延迟 <15ms  |
| P2-8 | 特征缓存机制       | `feature/cache.py` | 隔帧更新正常    | 每2帧更新   |

### 关键接口

```python
# 特征编码器接口
class BaseEncoder(ABC):
    def encode(
        self, 
        image: np.ndarray, 
        bbox: np.ndarray
    ) -> Optional[np.ndarray]:
        """返回特征向量或 None"""
        pass
```

### 验收方式

```bash
# P2 验收
uv run pytest tests/test_feature.py -v
uv run python demo/test_feature.py --input test.jpg
```

---

## 🎯 P3: 追踪核心 (1.5天)

### 任务清单

| ID   | 任务          | 输出          | 验收标准         |
| ---- | ------------- | ------------- | ---------------- |
| P3-1 | Kalman 滤波器 | `kalman.py`   | 预测/更新正确    |
| P3-2 | Track 类      | `manager.py`  | 状态机正确       |
| P3-3 | 代价矩阵计算  | `matching.py` | 数值正确         |
| P3-4 | Level-1 匹配  | `matching.py` | 高置信人脸匹配   |
| P3-5 | Level-2 匹配  | `matching.py` | 多特征 Hungarian |
| P3-6 | Level-3 匹配  | `matching.py` | 宽松 IoU 匹配    |
| P3-7 | Track Manager | `manager.py`  | ID 管理正确      |
| P3-8 | Gallery 更新  | `manager.py`  | EMA 更新正确     |

### 关键接口

```python
# Kalman 接口
class KalmanFilter:
    def predict(self) -> np.ndarray: ...
    def update(self, measurement: np.ndarray) -> None: ...

# 匹配接口
def cascade_matching(
    tracks: List[Track],
    detections: List[Detection],
    frame: np.ndarray
) -> Tuple[List[Tuple], List[int], List[int]]:
    """返回 (匹配对, 未匹配Track, 未匹配Detection)"""
    pass
```

### 验收方式

```bash
# P3 验收
uv run pytest tests/test_kalman.py -v
uv run pytest tests/test_matching.py -v
uv run pytest tests/test_manager.py -v
```

---

## 🔗 P4: 系统集成 (0.5天)

### 任务清单

| ID   | 任务          | 输出                | 验收标准     |
| ---- | ------------- | ------------------- | ------------ |
| P4-1 | 主 Tracker 类 | `tracker.py`        | 集成所有模块 |
| P4-2 | 视频 Demo     | `demo/run_video.py` | 可视化运行   |
| P4-3 | 端到端测试    | `tests/test_e2e.py` | 测试通过     |

### 关键接口

```python
# 主 Tracker 接口
class MultiModalTracker:
    def __init__(self, config_path: str): ...
    def update(self, frame: np.ndarray) -> List[Track]: ...
    def reset(self) -> None: ...
```

### 验收方式

```bash
# P4 验收
uv run python demo/run_video.py --input test_video.mp4
# 观察可视化输出，确认跟踪正常
```

---

## 🎮 P5: 交互控制 (1天)

### 任务清单

| ID   | 任务           | 输出                        | 验收标准          | 量化指标    |
| ---- | -------------- | --------------------------- | ----------------- | ----------- |
| P5-1 | 手部检测集成   | `src/gesture/palm.py`       | 检测到手部框      | 延迟 <20ms  |
| P5-2 | 手势分类器集成 | `src/gesture/classifier.py` | 识别 8 类手势     | 准确率 >90% |
| P5-3 | 手势控制逻辑   | `src/gesture/controller.py` | 手势启动/停止跟踪 | 响应 <100ms |
| P5-4 | KWS 模型集成   | `src/audio/kws.py`          | 识别语音命令      | 准确率 >90% |
| P5-5 | 音频流处理     | `src/audio/stream.py`       | 实时麦克风输入    | 延迟 <200ms |
| P5-6 | 语音控制逻辑   | `src/audio/controller.py`   | 语音启动/停止跟踪 | 响应 <300ms |
| P5-7 | 交互控制 Demo  | `demo/run_interactive.py`   | 手势+语音控制演示 | 功能完整    |

### 目录结构扩展

```
src/
├── gesture/                    # 手势识别模块
│   ├── __init__.py
│   ├── palm.py                 # MediaPipe Palm Detection
│   ├── classifier.py           # 手势分类器
│   └── controller.py           # 手势控制逻辑
├── audio/                      # 音频处理模块
│   ├── __init__.py
│   ├── kws.py                  # DS-CNN KWS 模型
│   ├── stream.py               # 音频流处理
│   └── controller.py           # 语音控制逻辑
```

### 关键接口

```python
# 手势控制器接口
class GestureController:
    def __init__(self, config: dict): ...
    def process(self, frame: np.ndarray) -> Optional[str]:
        """返回控制命令: 'start', 'stop', None"""
        pass

# 语音控制器接口
class VoiceController:
    def __init__(self, config: dict): ...
    def process(self, audio_chunk: np.ndarray) -> Optional[str]:
        """返回控制命令: 'start', 'stop', None"""
        pass

# 统一交互控制器
class InteractionController:
    def __init__(self, config: dict): ...
    def get_command(self, frame: np.ndarray, audio: np.ndarray) -> Optional[str]:
        """返回优先级最高的控制命令"""
        pass
```

### 手势命令映射

| 手势         | 命令    | 说明            |
| ------------ | ------- | --------------- |
| Open (张开)  | start   | 启动目标跟踪    |
| Close (握拳) | stop    | 停止目标跟踪    |
| Pointer      | select  | 选择目标 (预留) |
| OK           | confirm | 确认 (预留)     |

### 语音命令映射

| 语音命令       | 命令    | 说明         |
| -------------- | ------- | ------------ |
| "go" / "start" | start   | 启动目标跟踪 |
| "stop"         | stop    | 停止目标跟踪 |
| "yes"          | confirm | 确认 (预留)  |
| "no"           | cancel  | 取消 (预留)  |

### 验收方式

```bash
# P5 验收
uv run pytest tests/test_gesture.py -v
uv run pytest tests/test_kws.py -v
uv run python demo/run_interactive.py --mode gesture
uv run python demo/run_interactive.py --mode voice
uv run python demo/run_interactive.py --mode both
```

---

## 🎤 P5.5: 音频前端 3A + 自定义 KWS (1天)

### 任务清单

| ID     | 任务              | 输出                          | 验收标准          | 量化指标      |
| ------ | ----------------- | ----------------------------- | ----------------- | ------------- |
| P5.5-1 | DTLN NS 集成      | `src/audio/noise_suppress.py` | 噪声抑制有效      | SNR 提升 >5dB |
| P5.5-2 | WebRTC AEC 集成   | `src/audio/aec.py`            | 回声消除有效      | ERLE >10dB    |
| P5.5-3 | WebRTC AGC 集成   | `src/audio/agc.py`            | 增益控制有效      | 动态范围归一  |
| P5.5-4 | Silero VAD 集成   | `src/audio/vad.py`            | 语音检测准确      | F1 >95%       |
| P5.5-5 | 3A 流水线组装     | `src/audio/audio_frontend.py` | AEC→NS→AGC 流水线 | 延迟 <50ms    |
| P5.5-6 | openWakeWord 集成 | `src/audio/custom_kws.py`     | 唤醒词检测有效    | FRR <2%       |
| P5.5-7 | 自定义 KWS 训练   | `scripts/train_custom_kws.py` | 训练脚本可用      | 中文命令支持  |
| P5.5-8 | 音频 3A Demo      | `demo/run_audio_3a.py`        | 3A 效果可视化     | 功能完整      |

### 目录结构扩展

```
src/
├── audio/                       # 音频处理模块 (扩展)
│   ├── __init__.py
│   ├── kws.py                   # DS-CNN KWS (固定命令)
│   ├── custom_kws.py            # openWakeWord (自定义命令)
│   ├── noise_suppress.py        # DTLN 噪声抑制
│   ├── aec.py                   # WebRTC 回声消除
│   ├── agc.py                   # WebRTC 自动增益
│   ├── vad.py                   # Silero VAD
│   ├── audio_frontend.py        # 3A 流水线
│   ├── stream.py                # 音频流处理
│   └── controller.py            # 语音控制逻辑
scripts/
├── train_custom_kws.py          # 自定义 KWS 训练脚本
├── collect_audio_samples.py     # 音频样本采集工具
└── download_audio_models.sh     # 音频模型下载脚本
```

### 关键接口

```python
# 噪声抑制接口
class NoiseSupressor:
    def __init__(self, model_path: str): ...
    def process(self, audio_chunk: np.ndarray) -> np.ndarray:
        """返回噪声抑制后的音频"""
        pass

# 回声消除接口
class EchoCanceller:
    def __init__(self, sample_rate: int = 16000): ...
    def process(
        self, 
        mic_signal: np.ndarray, 
        ref_signal: np.ndarray
    ) -> np.ndarray:
        """返回回声消除后的音频"""
        pass

# 语音活动检测接口
class VoiceActivityDetector:
    def __init__(self, model_path: str): ...
    def detect(self, audio_chunk: np.ndarray) -> bool:
        """返回是否检测到语音"""
        pass

# 音频前端 3A 流水线接口
class AudioFrontend:
    def __init__(self, config: dict): ...
    def process(
        self, 
        mic_signal: np.ndarray, 
        ref_signal: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, bool]:
        """返回 (处理后音频, 是否有语音)"""
        pass

# 自定义 KWS 接口
class CustomKWS:
    def __init__(self, model_paths: List[str]): ...
    def detect(self, audio_chunk: np.ndarray) -> Optional[str]:
        """返回检测到的命令词或 None"""
        pass
    def add_model(self, model_path: str, command: str) -> None:
        """动态添加命令词模型"""
        pass
```

### 音频处理流水线

```
麦克风输入 (16kHz, 16bit mono)
    │
    ▼
┌─────────────────┐
│ EchoCanceller   │ ← 需要扬声器参考信号
│ (WebRTC AEC)    │   如无参考则跳过
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ NoiseSupressor  │ ← DTLN 神经网络
│ (DTLN)          │   维护 LSTM 状态
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ GainController  │ ← WebRTC AGC
│ (WebRTC AGC)    │
└─────────────────┘
    │
    ▼
┌─────────────────┐
│ VAD             │ ← Silero VAD
│ (Silero)        │   决定是否触发 KWS
└─────────────────┘
    │ (仅当 VAD=True)
    ▼
┌─────────────────┐
│ KWS             │ ← DS-CNN (固定命令)
│ (DS-CNN +       │   + openWakeWord (自定义)
│  openWakeWord)  │
└─────────────────┘
    │
    ▼
控制信号: start/stop/select/...
```

### 自定义命令词配置

```yaml
# config/audio.yaml
audio_frontend:
  sample_rate: 16000
  frame_size: 512       # 32ms @ 16kHz
  hop_size: 128         # 8ms

noise_suppression:
  model: "models/dtln_model_1.onnx"
  model_2: "models/dtln_model_2.onnx"  # DTLN 双模型

vad:
  model: "models/silero_vad.onnx"
  threshold: 0.5
  min_speech_duration: 0.25

custom_kws:
  models:
    - path: "models/kws_start.onnx"
      command: "start"
      aliases: ["kai_shi", "开始"]
    - path: "models/kws_stop.onnx"  
      command: "stop"
      aliases: ["ting_zhi", "停止"]
  threshold: 0.7
```

### 验收方式

```bash
# P5.5 验收
# 1. 音频 3A 测试
uv run pytest tests/test_noise_suppress.py -v
uv run pytest tests/test_vad.py -v
uv run python demo/run_audio_3a.py --input noisy.wav --output clean.wav

# 2. 自定义 KWS 测试
uv run pytest tests/test_custom_kws.py -v
uv run python demo/run_custom_kws.py --model models/kws_start.onnx

# 3. 完整音频流水线测试
uv run python demo/run_audio_pipeline.py --mode mic
```

---

## ⚡ P6: 优化调参 (1天)

### 任务清单

| ID   | 任务           | 输出         | 验收标准        | 量化目标  |
| ---- | -------------- | ------------ | --------------- | --------- |
| P6-1 | 性能 Profiling | 瓶颈分析报告 | 找到 Top-3 瓶颈 | -         |
| P6-2 | 内存优化       | 缓冲区复用   | 内存 ≤20MB      | 峰值监控  |
| P6-3 | 延迟优化       | 批处理/隔帧  | 延迟 ≤50ms      | P95 指标  |
| P6-4 | 参数调优       | 更新配置     | 指标达标        | MOTA/IDF1 |
| P6-5 | MOT 评估       | 评估报告     | MOTA ≥95%       | 单人场景  |
| P6-6 | 最终验收       | 验收报告     | 全部通过        | 见验收表  |

### 验收方式

```bash
# P6 验收
uv run python benchmark/latency_test.py
uv run python benchmark/memory_test.py
# 延迟 ≤50ms, 内存 ≤20MB
```

---

## 📊 里程碑

| 里程碑 | 完成阶段  | 交付物                    | 状态     |
| ------ | --------- | ------------------------- | -------- |
| M1     | P0 完成   | 项目骨架可运行            | ⬜ 待开始 |
| M2     | P1 完成   | 检测+质量评估可用         | ⬜ 待开始 |
| M3     | P2 完成   | 特征提取可用              | ⬜ 待开始 |
| M4     | P3 完成   | 追踪核心可用              | ⬜ 待开始 |
| M5     | P4 完成   | 端到端 Demo 可运行        | ⬜ 待开始 |
| M6     | P5 完成   | 基础手势+语音交互可用     | ⬜ 待开始 |
| M6.5   | P5.5 完成 | 音频 3A + 自定义 KWS 可用 | ⬜ 待开始 |
| M7     | P6 完成   | 性能达标，全部验收通过    | ⬜ 待开始 |

---

## 🚦 当前任务

**当前阶段**: P0 - 基础设施

**下一个任务**: P0-1 创建目录结构

**执行者**: Gemini 3 Pro

---

## 📎 附录

### A. 测试数据要求

| 数据                 | 用途            | 来源            | 要求                         |
| -------------------- | --------------- | --------------- | ---------------------------- |
| test.jpg             | 单帧测试        | 用户提供        | 640×480 RGB                  |
| test_video.mp4       | 端到端测试      | 用户提供        | 30FPS, 640×480               |
| 多人场景视频         | 复杂场景测试    | 用户提供        | 包含交叉/重叠                |
| test_audio.wav       | 语音命令测试    | 用户提供        | 16kHz, 单声道                |
| noisy_audio.wav      | 噪声抑制测试    | 用户提供        | 包含背景噪声                 |

### A.1 测试数据集规范

**必需测试场景** (验收前必须覆盖):

| 场景类型       | 视频数量 | 时长要求 | 具体要求                                     |
| -------------- | -------- | -------- | -------------------------------------------- |
| 单人正面       | ≥2       | ≥30s     | 目标面对摄像头，正常行走                     |
| 单人背面       | ≥2       | ≥30s     | 目标背对摄像头持续行走                       |
| 单人转身       | ≥2       | ≥30s     | 目标在视频中完成正面→背面→正面转换           |
| 单人遮挡       | ≥2       | ≥30s     | 目标被物体/人短暂遮挡 (<3s)                  |
| 多人交叉       | ≥3       | ≥60s     | 2-3 人轨迹交叉，无严重重叠                   |
| 多人重叠       | ≥2       | ≥30s     | 2 人严重重叠 (IoU>0.5)                       |
| 远近切换       | ≥2       | ≥30s     | 目标从远处走近或从近处走远                   |
| 光照变化       | ≥1       | ≥30s     | 包含逆光或明暗变化                           |
| 快速运动       | ≥1       | ≥15s     | 目标快速移动 (>100px/帧)                     |

**推荐开源数据集**:

| 数据集       | 用途              | 链接                                               |
| ------------ | ----------------- | -------------------------------------------------- |
| MOT17        | 多目标追踪评估    | https://motchallenge.net/data/MOT17/               |
| MOT20        | 密集场景追踪      | https://motchallenge.net/data/MOT20/               |
| Market-1501  | ReID 特征验证     | https://zheng-lab.cecs.anu.edu.au/Project/project_reid.html |
| LFW          | 人脸特征验证      | http://vis-www.cs.umass.edu/lfw/                   |
| WiderFace    | 人脸检测评估      | http://shuoyang1213.me/WIDERFACE/                  |
| COCO-Person  | 人体检测评估      | https://cocodataset.org/                           |

**音频测试数据**:

| 数据类型       | 数量  | 要求                                       |
| -------------- | ----- | ------------------------------------------ |
| 安静环境命令   | ≥20条 | 每个命令词 ≥5 条                           |
| 嘈杂环境命令   | ≥20条 | SNR < 10dB 背景噪声                        |
| 负样本         | ≥50条 | 非命令语音、纯噪声                         |
| 自定义命令词   | ≥30条 | 中文命令词 (开始/停止/选择) 各 ≥10 条      |

**数据标注格式** (MOT Challenge 格式):

```
# gt.txt 格式
# <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <class>, <visibility>
1, 1, 100, 200, 50, 120, 1, 1, 1.0
1, 2, 300, 180, 55, 130, 1, 1, 0.8
2, 1, 105, 198, 51, 121, 1, 1, 1.0
...
```

### B. 风险清单

| 风险            | 影响       | 概率 | 缓解措施                                 |
| --------------- | ---------- | ---- | ---------------------------------------- |
| ONNX 模型不可用 | 无法推理   | 低   | 先用 Mock 完成逻辑，已验证模型来源       |
| 内存超限        | 无法部署   | 低   | 早期 Profiling，预算 12MB < 20MB 限制    |
| 延迟超标        | 无法实时   | 低   | 隔帧 + 批处理，预估 16.8 GOPS < 100 GOPS |
| INT8 精度损失   | 准确率下降 | 低   | 各模型精度损失 < 3%，可接受范围          |
| 多目标交叉      | ID Switch  | 高   | 三级级联匹配 + 外观 Gallery + EMA 更新   |
| 遮挡恢复失败    | 目标丢失   | 中   | Short/Long-term 恢复 + 双模态冗余        |
| 背部跟踪失效    | 目标丢失   | 中   | 人体 ReID + 颜色/纹理特征冗余            |
| 噪声环境语音    | 命令误识   | 中   | DTLN 3A 预处理 + VAD 门控                |

### B.1 待完善与优化清单

#### 高优先级 (P0/P1)

| 项目                   | 当前状态     | 目标状态          | 负责阶段 |
| ---------------------- | ------------ | ----------------- | -------- |
| 背部跟踪增强           | 架构已定义   | 需实现自适应权重  | P3       |
| 多人交叉处理           | 策略已定义   | 需实现交叉检测    | P3       |
| Gallery EMA 更新       | 参数已定义   | 需实现质量门控    | P3       |
| 测试数据集准备         | 需求已定义   | 需收集/标注       | P4       |
| MOT 评估脚本           | 未实现       | 需集成评估工具    | P6       |

#### 中优先级 (P2)

| 项目                   | 当前状态     | 目标状态          | 负责阶段 |
| ---------------------- | ------------ | ----------------- | -------- |
| 骨架辅助识别           | 架构预留     | 可选扩展          | 未规划   |
| 多目标同时跟踪         | 支持但未优化 | 需优化 ID 分配    | P6       |
| 自定义命令词训练       | 接口已定义   | 需提供训练脚本    | P5.5     |
| 中文语音命令           | 方案已选型   | 需训练模型        | P5.5     |

#### 低优先级 (P3+)

| 项目                   | 当前状态     | 目标状态          | 说明             |
| ---------------------- | ------------ | ----------------- | ---------------- |
| 多摄像头融合           | 未规划       | 未来扩展          | 需要额外硬件     |
| 3D 位置估计            | 未规划       | 未来扩展          | 需要深度信息     |
| 在线学习更新           | 未规划       | 未来扩展          | 内存/算力受限    |

#### 架构待确认项

| 项目                           | 问题                             | 建议                             |
| ------------------------------ | -------------------------------- | -------------------------------- |
| Kalman 参数调优                | 当前为经验值                     | 需实测调整 Q/R 矩阵              |
| 匹配阈值调优                   | Level 1/2/3 阈值需实测           | 在真实数据上调参                 |
| 特征融合权重                   | 自适应权重需验证                 | 可能需要针对场景微调             |
| DTLN 延迟影响                  | 40ms 算法延迟                    | 需验证对实时性影响               |

#### 代码实现注意事项

```python
# 待实现的关键函数 (P3 阶段)

def detect_crossing_risk(tracks: List[Track]) -> List[Tuple[int, int]]:
    """
    检测轨迹交叉风险。
    TODO: 实现 IoU 计算和交叉预测
    """
    pass

def adaptive_weights_for_back_tracking(face_quality: float) -> dict:
    """
    背部跟踪时的自适应权重。
    TODO: 根据 face_quality 动态调整
    """
    pass

def gallery_quality_gate(feature: np.ndarray, quality: float, 
                         threshold: float) -> bool:
    """
    Gallery 更新质量门控。
    TODO: 只有高质量特征才更新 Gallery
    """
    pass
```

### C. 模型获取检查清单

**核心追踪模型**

| 模型           | 来源                                                                              | 状态     | 备注             |
| -------------- | --------------------------------------------------------------------------------- | -------- | ---------------- |
| UltraFace-slim | [GitHub](https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB)   | ✅ 已验证 | ONNX 直接可用    |
| YOLO-FastestV2 | [GitHub](https://github.com/dog-qiuqiu/Yolo-FastestV2)                            | ✅ 已验证 | 需 PyTorch→ONNX  |
| MobileFaceNet  | [PINTO](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/435_MobileFaceNet) | ✅ 已验证 | ONNX + INT8 可用 |
| OSNet-x0.25    | [PINTO](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/429_OSNet)         | ✅ 已验证 | ONNX 版本可用    |

**交互控制模型**

| 模型                    | 来源                                                                                     | 状态     | 备注                |
| ----------------------- | ---------------------------------------------------------------------------------------- | -------- | ------------------- |
| MediaPipe Palm          | [PINTO](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/033_Hand_Detection)       | ✅ 已验证 | palm_detection_full |
| Hand Gesture Classifier | [PINTO](https://github.com/Kazuhito00/hand-gesture-recognition-using-onnx)               | ✅ 已验证 | 5 类手势 ONNX       |
| DS-CNN Small KWS        | [ARM ML Zoo](https://github.com/ARM-software/ML-zoo/tree/master/models/keyword_spotting) | ✅ 已验证 | INT8 TFLite ~20KB   |

**音频前端模型 (3A + 自定义 KWS)**

| 模型            | 来源                                                                     | 状态     | 备注                  |
| --------------- | ------------------------------------------------------------------------ | -------- | --------------------- |
| DTLN (NS)       | [PINTO](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/117_DTLN) | ✅ 已验证 | 双模型架构 ~1.8MB     |
| Silero VAD      | [GitHub](https://github.com/snakers4/silero-vad)                         | ✅ 已验证 | ONNX ~2MB             |
| openWakeWord    | [GitHub](https://github.com/dscripka/openWakeWord)                       | ✅ 已验证 | 支持自定义训练 ~1.2MB |
| WebRTC APM      | [GitHub](https://github.com/niccokunzmann/webrtc-audio-processing-py)    | ✅ 已验证 | AEC + AGC (DSP)       |
| Mycroft Precise | [GitHub](https://github.com/MycroftAI/mycroft-precise)                   | ✅ 已验证 | 备选自定义 KWS ~1MB   |

> 📌 详细下载命令见 [TECHNICAL_REQUIREMENTS.md](TECHNICAL_REQUIREMENTS.md#模型下载来源)
