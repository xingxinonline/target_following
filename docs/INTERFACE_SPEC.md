# 模块接口规范

本文档定义各模块之间的接口规范，供代码实现参考。

---

## 📋 文档信息

| 项目 | 内容                     |
| ---- | ------------------------ |
| 版本 | v1.0                     |
| 状态 | 草稿                     |
| 作者 | Claude 4.5 Opus (架构师) |
| 日期 | 2025-12-19               |

---

## 🧱 核心数据结构

### Detection (检测结果)

```python
@dataclass
class Detection:
    """单个检测结果"""
    bbox: np.ndarray          # [x1, y1, x2, y2], float32
    confidence: float         # 置信度 [0, 1]
    class_id: int             # 0=face, 1=body
    
    # 可选字段 (后续流程填充)
    quality: Optional[float] = None           # 质量分数
    face_feature: Optional[np.ndarray] = None # 128-d
    body_feature: Optional[np.ndarray] = None # 256-d
    color_hist: Optional[np.ndarray] = None   # 48-d
    lbp_feature: Optional[np.ndarray] = None  # 16-d
    geo_feature: Optional[np.ndarray] = None  # 8-d
```

### Track (轨迹)

```python
@dataclass
class Track:
    """单个跟踪轨迹"""
    track_id: int                    # 唯一 ID
    state: str                       # 'tentative' | 'confirmed' | 'lost'
    bbox: np.ndarray                 # 当前预测框 [x1, y1, x2, y2]
    
    # Kalman 状态
    kalman: KalmanFilter             # Kalman 滤波器实例
    
    # 特征 Gallery
    face_gallery: List[np.ndarray]   # 人脸特征历史 (最多10个)
    body_gallery: List[np.ndarray]   # 人体特征历史 (最多10个)
    color_template: np.ndarray       # 颜色模板 (EMA 更新)
    
    # 统计信息
    hits: int                        # 连续匹配次数
    age: int                         # 轨迹存活帧数
    time_since_update: int           # 自上次更新的帧数
    
    # 关联的检测
    face_detection: Optional[Detection] = None
    body_detection: Optional[Detection] = None
```

---

## 🔍 Layer 1: 检测器接口

### BaseDetector

```python
from abc import ABC, abstractmethod
from typing import List
import numpy as np

class BaseDetector(ABC):
    """检测器基类"""
    
    def __init__(self, model_path: str, conf_threshold: float = 0.5):
        """
        Args:
            model_path: ONNX 模型路径
            conf_threshold: 置信度阈值
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
    
    @abstractmethod
    def detect(self, image: np.ndarray) -> List[Detection]:
        """
        执行检测。
        
        Args:
            image: BGR 图像, shape=(H, W, 3), dtype=uint8
            
        Returns:
            检测结果列表，按置信度降序排列
        """
        pass
    
    @abstractmethod
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """预处理图像"""
        pass
    
    @abstractmethod
    def postprocess(self, outputs: np.ndarray) -> List[Detection]:
        """后处理输出"""
        pass
```

### FaceDetector

```python
class FaceDetector(BaseDetector):
    """UltraFace 人脸检测器"""
    
    INPUT_SIZE = (320, 240)  # W, H
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """返回 class_id=0 的人脸检测结果"""
        pass
```

### BodyDetector

```python
class BodyDetector(BaseDetector):
    """YOLO-FastestV2 人体检测器"""
    
    INPUT_SIZE = (320, 320)  # W, H
    
    def detect(self, image: np.ndarray) -> List[Detection]:
        """返回 class_id=1 的人体检测结果"""
        pass
```

---

## 📊 Layer 2: 质量评估接口

### 人脸质量

```python
def compute_face_quality(
    image: np.ndarray,
    bbox: np.ndarray,
    config: Optional[dict] = None
) -> float:
    """
    计算人脸质量分数。
    
    q_face = 0.35 * q_geometry + 0.35 * q_clarity + 0.30 * q_occlusion
    
    Args:
        image: 原图 (BGR)
        bbox: 人脸框 [x1, y1, x2, y2]
        config: 可选配置
        
    Returns:
        质量分数 [0, 1]
    """
    pass

def compute_geometry_score(bbox: np.ndarray, image_shape: tuple) -> float:
    """几何分数: 大小 + 位置"""
    pass

def compute_clarity_score(image: np.ndarray, bbox: np.ndarray) -> float:
    """清晰度分数: Laplacian 方差"""
    pass

def compute_occlusion_score(image: np.ndarray, bbox: np.ndarray) -> float:
    """遮挡分数: 边缘完整性"""
    pass
```

### 人体质量

```python
def compute_body_quality(
    image: np.ndarray,
    bbox: np.ndarray,
    config: Optional[dict] = None
) -> float:
    """
    计算人体质量分数。
    
    q_body = 0.25 * q_area + 0.40 * q_completeness + 0.20 * q_blur + 0.15 * q_ar
    
    Returns:
        质量分数 [0, 1]
    """
    pass
```

---

## 🧬 Layer 3: 特征提取接口

### BaseEncoder

```python
class BaseEncoder(ABC):
    """特征编码器基类"""
    
    @abstractmethod
    def encode(
        self, 
        image: np.ndarray, 
        bbox: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        提取特征向量。
        
        Args:
            image: 原图 (BGR)
            bbox: 目标框 [x1, y1, x2, y2]
            
        Returns:
            L2 归一化的特征向量，或 None (提取失败)
        """
        pass
```

### FaceEncoder

```python
class FaceEncoder(BaseEncoder):
    """MobileFaceNet 人脸特征"""
    
    INPUT_SIZE = (112, 112)
    OUTPUT_DIM = 128
    
    def encode(self, image: np.ndarray, bbox: np.ndarray) -> Optional[np.ndarray]:
        """返回 128-d L2 归一化向量"""
        pass
```

### BodyEncoder

```python
class BodyEncoder(BaseEncoder):
    """OSNet-x0.25 人体特征"""
    
    INPUT_SIZE = (128, 256)  # W, H
    OUTPUT_DIM = 256
    
    def encode(self, image: np.ndarray, bbox: np.ndarray) -> Optional[np.ndarray]:
        """返回 256-d L2 归一化向量"""
        pass
```

### 传统特征

```python
def extract_color_histogram(
    image: np.ndarray, 
    bbox: np.ndarray,
    bins: int = 16
) -> np.ndarray:
    """
    提取 HSV 颜色直方图。
    
    Returns:
        48-d 向量 (H:16 + S:16 + V:16)
    """
    pass

def extract_lbp_feature(
    image: np.ndarray, 
    bbox: np.ndarray
) -> np.ndarray:
    """
    提取 LBP 纹理特征。
    
    Returns:
        16-d 向量
    """
    pass

def extract_geometric_feature(bbox: np.ndarray) -> np.ndarray:
    """
    提取几何特征。
    
    Returns:
        8-d 向量 [cx, cy, w, h, aspect, area, diag, ...]
    """
    pass
```

---

## 🎯 Layer 4: Kalman 滤波器接口

```python
class KalmanFilter:
    """
    状态空间: [u, v, s, r, u̇, v̇, ṡ]
    - u, v: bbox 中心坐标
    - s: bbox 面积
    - r: bbox 宽高比 (常量)
    - u̇, v̇, ṡ: 速度
    
    观测空间: [u, v, s, r]
    """
    
    def __init__(self, bbox: np.ndarray):
        """
        从初始 bbox 初始化。
        
        Args:
            bbox: [x1, y1, x2, y2]
        """
        pass
    
    def predict(self) -> np.ndarray:
        """
        预测下一状态。
        
        Returns:
            预测的 bbox [x1, y1, x2, y2]
        """
        pass
    
    def update(self, bbox: np.ndarray) -> None:
        """
        用观测更新状态。
        
        Args:
            bbox: 观测的 bbox [x1, y1, x2, y2]
        """
        pass
    
    def get_state(self) -> np.ndarray:
        """返回当前状态 [u, v, s, r, u̇, v̇, ṡ]"""
        pass
    
    def gating_distance(
        self, 
        measurement: np.ndarray
    ) -> float:
        """
        计算 Mahalanobis 距离用于门控。
        
        Returns:
            马氏距离
        """
        pass
```

---

## 🔗 Layer 5: 匹配接口

```python
def cascade_matching(
    tracks: List[Track],
    detections: List[Detection],
    frame: np.ndarray,
    config: dict
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    三级级联匹配。
    
    Level 1: 高置信人脸匹配 (face_quality > 0.7)
    Level 2: 多特征联合 Hungarian
    Level 3: 宽松 IoU 匹配
    
    Args:
        tracks: 当前轨迹列表
        detections: 当前检测列表
        frame: 当前帧图像
        config: 匹配配置
        
    Returns:
        (matches, unmatched_tracks, unmatched_detections)
        - matches: [(track_idx, det_idx), ...]
        - unmatched_tracks: [track_idx, ...]
        - unmatched_detections: [det_idx, ...]
    """
    pass

def compute_cost_matrix(
    tracks: List[Track],
    detections: List[Detection],
    metric: str = 'combined'
) -> np.ndarray:
    """
    计算代价矩阵。
    
    Args:
        metric: 'iou' | 'cosine' | 'combined'
        
    Returns:
        代价矩阵 shape=(len(tracks), len(detections))
    """
    pass
```

---

## 🗂️ Layer 6: 轨迹管理接口

```python
class TrackManager:
    """轨迹管理器"""
    
    def __init__(self, config: dict):
        self.tracks: List[Track] = []
        self.next_id: int = 1
        self.config = config
    
    def predict(self) -> None:
        """对所有 Track 执行 Kalman 预测"""
        pass
    
    def update(
        self, 
        matches: List[Tuple[int, int]],
        unmatched_tracks: List[int],
        unmatched_detections: List[int],
        detections: List[Detection]
    ) -> None:
        """
        更新轨迹状态。
        
        - 匹配的: Kalman update + Gallery update
        - 未匹配 Track: time_since_update += 1
        - 未匹配 Detection: 新建 Track
        """
        pass
    
    def get_active_tracks(self) -> List[Track]:
        """返回 confirmed 状态的轨迹"""
        pass
    
    def cleanup(self) -> None:
        """清理超时的 lost 轨迹"""
        pass
```

---

## 🎮 主 Tracker 接口

```python
class MultiModalTracker:
    """多模态目标追踪器 - 主入口"""
    
    def __init__(self, config_path: str):
        """
        初始化所有子模块。
        
        Args:
            config_path: 配置文件路径
        """
        pass
    
    def update(self, frame: np.ndarray) -> List[Track]:
        """
        处理单帧。
        
        Pipeline:
        1. 人脸检测 + 人体检测
        2. 质量评估
        3. 特征提取 (隔帧)
        4. Kalman 预测
        5. 级联匹配
        6. 轨迹更新
        
        Args:
            frame: BGR 图像
            
        Returns:
            活跃轨迹列表
        """
        pass
    
    def reset(self) -> None:
        """重置所有状态"""
        pass
    
    @property
    def frame_count(self) -> int:
        """当前帧号"""
        pass
```

---

## 📎 附录: 特征距离计算

```python
def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """余弦距离 = 1 - 余弦相似度"""
    return 1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def iou_distance(bbox1: np.ndarray, bbox2: np.ndarray) -> float:
    """IoU 距离 = 1 - IoU"""
    pass

def combined_distance(
    track: Track, 
    detection: Detection,
    weights: dict
) -> float:
    """
    组合距离。
    
    d = w_face * d_face + w_body * d_body + w_motion * d_motion + w_color * d_color
    """
    pass
```

---

## 🎮 交互控制模块接口

### InteractionCommand (控制命令枚举)

```python
from enum import Enum

class InteractionCommand(Enum):
    """交互控制命令"""
    NONE = 0            # 无命令
    START_TRACKING = 1  # 启动追踪
    STOP_TRACKING = 2   # 停止追踪
```

### InteractionEvent (交互事件)

```python
@dataclass
class InteractionEvent:
    """交互事件数据结构"""
    command: InteractionCommand      # 控制命令
    source: str                      # 来源: "gesture" | "voice"
    confidence: float                # 置信度 [0, 1]
    timestamp: float                 # 时间戳 (秒)
    raw_data: Optional[dict] = None  # 原始数据 (调试用)
```

### GestureController

```python
class GestureController:
    """手势控制器"""
    
    def __init__(
        self,
        palm_model_path: str,
        gesture_model_path: str,
        palm_threshold: float = 0.6,
        gesture_threshold: float = 0.7,
        hold_frames: int = 5
    ):
        """
        Args:
            palm_model_path: MediaPipe Palm Detection ONNX 模型路径
            gesture_model_path: 手势分类器 ONNX 模型路径
            palm_threshold: 手掌检测置信度阈值
            gesture_threshold: 手势分类置信度阈值
            hold_frames: 手势确认所需连续帧数
        """
        pass
    
    def process_frame(self, image: np.ndarray) -> Optional[InteractionEvent]:
        """
        处理单帧图像，识别手势命令。
        
        Args:
            image: BGR 图像, shape=(H, W, 3), dtype=uint8
            
        Returns:
            识别到的交互事件，或 None
            
        手势映射:
            - Open Palm (张开手) → START_TRACKING
            - Closed Fist (握拳) → STOP_TRACKING
        """
        pass
    
    def reset(self) -> None:
        """重置内部状态"""
        pass
```

### AudioFrontend (音频前端 3A 流水线)

```python
@dataclass
class AudioFrontendOutput:
    """音频前端处理输出"""
    processed_audio: np.ndarray      # 处理后的音频, shape=(N,), dtype=float32
    is_speech: bool                  # 是否检测到语音活动
    speech_probability: float        # 语音概率 [0, 1]
    snr_improvement_db: float        # SNR 提升估计 (dB)
    processing_latency_ms: float     # 处理延迟 (ms)


class AudioFrontend:
    """
    音频前端 3A 流水线。
    
    处理流程: AEC → NS (DTLN) → AGC → VAD
    """
    
    SAMPLE_RATE = 16000
    FRAME_SIZE = 512    # 32ms @ 16kHz
    HOP_SIZE = 128      # 8ms @ 16kHz
    
    def __init__(
        self,
        dtln_model_1_path: str,
        dtln_model_2_path: str,
        vad_model_path: str,
        enable_aec: bool = True,
        enable_agc: bool = True,
        vad_threshold: float = 0.5
    ):
        """
        Args:
            dtln_model_1_path: DTLN 第一个模型路径 (时域特征)
            dtln_model_2_path: DTLN 第二个模型路径 (频域细化)
            vad_model_path: Silero VAD 模型路径
            enable_aec: 是否启用回声消除
            enable_agc: 是否启用自动增益控制
            vad_threshold: VAD 阈值 [0, 1]
        """
        pass
    
    def process(
        self,
        mic_signal: np.ndarray,
        ref_signal: Optional[np.ndarray] = None
    ) -> AudioFrontendOutput:
        """
        处理音频帧，返回增强后的音频和 VAD 结果。
        
        Args:
            mic_signal: 麦克风输入, shape=(N,), dtype=float32, 归一化到 [-1, 1]
            ref_signal: 扬声器参考信号 (AEC 用), 可选
            
        Returns:
            AudioFrontendOutput 包含处理结果
            
        注意:
            - 维护 DTLN LSTM 隐藏状态
            - 支持流式处理 (每次处理一帧)
        """
        pass
    
    def reset(self) -> None:
        """重置所有内部状态 (LSTM 隐藏状态等)"""
        pass


class NoiseSupressor:
    """
    DTLN 噪声抑制器。
    
    双模型架构，支持流式推理。
    """
    
    def __init__(
        self,
        model_1_path: str,
        model_2_path: str,
        frame_size: int = 512,
        hop_size: int = 128
    ):
        """
        Args:
            model_1_path: DTLN 模型 1 路径 (时域特征编码)
            model_2_path: DTLN 模型 2 路径 (频域细化)
            frame_size: 帧长 (samples)
            hop_size: 帧移 (samples)
        """
        pass
    
    def process(self, audio_frame: np.ndarray) -> np.ndarray:
        """
        处理单帧音频，返回降噪后的音频。
        
        Args:
            audio_frame: 输入帧, shape=(frame_size,), dtype=float32
            
        Returns:
            降噪后的帧, shape=(hop_size,), dtype=float32
            
        注意:
            - 内部维护 LSTM 隐藏状态
            - 首次调用会有 (frame_size - hop_size) 的初始延迟
        """
        pass
    
    def reset(self) -> None:
        """重置 LSTM 隐藏状态"""
        pass


class VoiceActivityDetector:
    """
    Silero VAD 语音活动检测器。
    """
    
    def __init__(
        self,
        model_path: str,
        threshold: float = 0.5,
        min_speech_duration_ms: float = 250.0,
        min_silence_duration_ms: float = 100.0
    ):
        """
        Args:
            model_path: Silero VAD ONNX 模型路径
            threshold: 语音检测阈值 [0, 1]
            min_speech_duration_ms: 最小语音持续时间 (ms)
            min_silence_duration_ms: 最小静音持续时间 (ms)
        """
        pass
    
    def detect(self, audio: np.ndarray) -> Tuple[bool, float]:
        """
        检测语音活动。
        
        Args:
            audio: 音频帧, shape=(N,), dtype=float32
            
        Returns:
            (is_speech, probability): 是否为语音, 语音概率
        """
        pass
    
    def reset(self) -> None:
        """重置内部状态"""
        pass


class EchoCanceller:
    """
    WebRTC AEC 回声消除器。
    """
    
    def __init__(self, sample_rate: int = 16000):
        """
        Args:
            sample_rate: 采样率
        """
        pass
    
    def process(
        self,
        mic_signal: np.ndarray,
        ref_signal: np.ndarray
    ) -> np.ndarray:
        """
        消除回声。
        
        Args:
            mic_signal: 麦克风输入
            ref_signal: 扬声器参考信号
            
        Returns:
            回声消除后的信号
        """
        pass


class AutoGainController:
    """
    WebRTC AGC 自动增益控制器。
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        target_level_dbfs: float = -3.0
    ):
        """
        Args:
            sample_rate: 采样率
            target_level_dbfs: 目标电平 (dBFS)
        """
        pass
    
    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        应用增益控制。
        
        Args:
            audio: 输入音频
            
        Returns:
            增益调整后的音频
        """
        pass
```

### CustomKWS (自定义命令词识别)

```python
@dataclass
class CustomKWSResult:
    """自定义命令词识别结果"""
    command: Optional[str]           # 识别到的命令 (None 表示无命令)
    confidence: float                # 置信度 [0, 1]
    model_source: str                # 来源: "ds_cnn" | "openwakeword" | "precise"
    raw_keyword: str                 # 原始关键词 (如 "kai_shi")
    timestamp: float                 # 时间戳 (秒)


class CustomKWS:
    """
    自定义命令词识别器 (基于 openWakeWord)。
    
    支持动态添加/移除命令词模型。
    """
    
    def __init__(
        self,
        threshold: float = 0.7,
        frame_size_ms: float = 80.0
    ):
        """
        Args:
            threshold: 默认检测阈值
            frame_size_ms: 帧长 (毫秒)
        """
        pass
    
    def add_model(
        self,
        model_path: str,
        command: str,
        aliases: Optional[List[str]] = None,
        threshold: Optional[float] = None
    ) -> None:
        """
        添加命令词模型。
        
        Args:
            model_path: ONNX 模型路径
            command: 对应的控制命令 (如 "start", "stop")
            aliases: 命令别名列表 (如 ["kai_shi", "开始"])
            threshold: 此模型的检测阈值 (可选，使用默认值)
        """
        pass
    
    def remove_model(self, model_path: str) -> None:
        """
        移除命令词模型。
        
        Args:
            model_path: 要移除的模型路径
        """
        pass
    
    def detect(self, audio: np.ndarray) -> CustomKWSResult:
        """
        检测自定义命令词。
        
        Args:
            audio: 音频帧, shape=(N,), dtype=float32, 采样率 16kHz
            
        Returns:
            CustomKWSResult 包含识别结果
            
        注意:
            - 同时运行所有已加载的命令词模型
            - 返回置信度最高的命令 (若超过阈值)
        """
        pass
    
    def list_models(self) -> List[Dict[str, Any]]:
        """
        列出所有已加载的命令词模型。
        
        Returns:
            模型信息列表，每项包含 {model_path, command, aliases, threshold}
        """
        pass
    
    def reset(self) -> None:
        """重置所有模型的内部状态"""
        pass


class KWSFusion:
    """
    KWS 融合器 (固定命令 + 自定义命令)。
    
    优先级: 固定命令 (DS-CNN) > 自定义命令 (openWakeWord)
    """
    
    def __init__(
        self,
        ds_cnn_model_path: str,
        ds_cnn_threshold: float = 0.8,
        custom_kws: Optional[CustomKWS] = None
    ):
        """
        Args:
            ds_cnn_model_path: DS-CNN Small 模型路径
            ds_cnn_threshold: DS-CNN 置信度阈值
            custom_kws: 自定义 KWS 实例 (可选)
        """
        pass
    
    def detect(self, audio: np.ndarray) -> CustomKWSResult:
        """
        融合检测固定和自定义命令词。
        
        Args:
            audio: 音频帧
            
        Returns:
            融合后的识别结果
            
        优先级:
            1. DS-CNN 固定命令 (go/start/stop/yes/no...)
            2. 自定义命令词
        """
        pass
```

### VoiceController

```python
class VoiceController:
    """语音控制器 (集成音频前端 3A + KWS 融合)"""
    
    SAMPLE_RATE = 16000
    WINDOW_SIZE = 1000  # 1秒 = 16000 samples
    
    def __init__(
        self,
        audio_frontend: Optional[AudioFrontend] = None,
        kws_fusion: Optional[KWSFusion] = None,
        kws_model_path: str = None,  # 向后兼容
        confidence_threshold: float = 0.8
    ):
        """
        Args:
            audio_frontend: 音频前端 3A 实例 (可选，用于噪声环境)
            kws_fusion: KWS 融合器实例 (可选)
            kws_model_path: DS-CNN Small KWS 模型路径 (向后兼容)
            confidence_threshold: KWS 置信度阈值
        """
        pass
    
    def process_audio(self, audio: np.ndarray) -> Optional[InteractionEvent]:
        """
        处理音频片段，识别语音命令。
        
        处理流程:
            1. 音频前端 3A 预处理 (若启用)
            2. VAD 检测 (若 VAD 返回 False，跳过 KWS)
            3. KWS 融合检测
            4. 生成交互事件
        
        Args:
            audio: 音频数据, shape=(N,), dtype=float32, 采样率 16kHz
            
        Returns:
            识别到的交互事件，或 None
            
        语音映射:
            - "go" / "start" / "kai_shi" → START_TRACKING
            - "stop" / "ting_zhi" → STOP_TRACKING
            - "select" / "xuan_ze" → SELECT_TARGET (扩展)
        """
        pass
    
    def process_audio_with_ref(
        self,
        mic_audio: np.ndarray,
        ref_audio: np.ndarray
    ) -> Optional[InteractionEvent]:
        """
        处理带参考信号的音频 (用于 AEC)。
        
        Args:
            mic_audio: 麦克风音频
            ref_audio: 扬声器参考音频
            
        Returns:
            识别到的交互事件，或 None
        """
        pass
    
    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """
        提取 MFCC 特征。
        
        Args:
            audio: 原始音频
            
        Returns:
            MFCC 特征, shape=(49, 10), dtype=float32
        """
        pass
    
    def reset(self) -> None:
        """重置内部状态 (包括音频前端和 KWS)"""
        pass
```

### InteractionController

```python
class InteractionController:
    """交互控制器 (融合手势+语音)"""
    
    def __init__(
        self,
        gesture_controller: Optional[GestureController] = None,
        voice_controller: Optional[VoiceController] = None,
        cooldown_ms: float = 2000.0
    ):
        """
        Args:
            gesture_controller: 手势控制器实例
            voice_controller: 语音控制器实例
            cooldown_ms: 命令冷却时间 (防抖)
        """
        pass
    
    def update(
        self,
        image: Optional[np.ndarray] = None,
        audio: Optional[np.ndarray] = None
    ) -> Optional[InteractionEvent]:
        """
        更新交互状态，返回融合后的控制命令。
        
        优先级: 手势 > 语音 (当同时触发时)
        
        Args:
            image: 当前帧图像 (手势识别用)
            audio: 当前音频片段 (语音识别用)
            
        Returns:
            融合后的交互事件，或 None (在冷却期或无命令)
        """
        pass
    
    @property
    def is_tracking_enabled(self) -> bool:
        """当前追踪是否启用"""
        pass
    
    def reset(self) -> None:
        """重置所有状态"""
        pass
```

### 与 MultiModalTracker 的集成

```python
class MultiModalTracker:
    """主追踪器 (带交互控制)"""
    
    def __init__(
        self,
        config: dict,
        interaction_controller: Optional[InteractionController] = None
    ):
        """
        Args:
            config: 配置字典
            interaction_controller: 交互控制器 (可选)
        """
        self.interaction = interaction_controller
        self._tracking_enabled = True
    
    def update(
        self,
        frame: np.ndarray,
        audio: Optional[np.ndarray] = None
    ) -> List[Track]:
        """
        处理单帧，返回活跃轨迹。
        
        Args:
            frame: BGR 图像
            audio: 音频片段 (可选)
            
        Returns:
            活跃轨迹列表 (追踪禁用时返回空列表)
        """
        # 1. 处理交互控制
        if self.interaction:
            event = self.interaction.update(frame, audio)
            if event:
                if event.command == InteractionCommand.START_TRACKING:
                    self._tracking_enabled = True
                elif event.command == InteractionCommand.STOP_TRACKING:
                    self._tracking_enabled = False
        
        # 2. 追踪禁用时返回空列表
        if not self._tracking_enabled:
            return []
        
        # 3. 执行追踪流水线
        # ...
        pass
```
