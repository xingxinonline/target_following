"""数据结构定义模块"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from src.tracking.kalman import KalmanBoxTracker


class TrackState(Enum):
    """轨迹状态枚举"""
    TENTATIVE = 1   # 待确认
    CONFIRMED = 2   # 已确认
    LOST = 3        # 丢失
    DELETED = 4     # 已删除


@dataclass
class Detection:
    """单次检测结果"""
    # 人体 (必需)
    body_bbox: np.ndarray           # [x1, y1, x2, y2]
    body_crop: np.ndarray           # RGB image
    body_quality: float = 0.0
    body_embedding: Optional[np.ndarray] = None  # 256-d
    
    # 人脸 (可选)
    face_bbox: Optional[np.ndarray] = None
    face_crop: Optional[np.ndarray] = None
    face_quality: float = 0.0
    face_embedding: Optional[np.ndarray] = None  # 128-d
    face_landmarks: Optional[np.ndarray] = None  # 5点关键点
    
    # 传统特征
    color_feat: Optional[np.ndarray] = None      # 48-d
    lbp_feat: Optional[np.ndarray] = None        # 16-d
    geo_feat: Optional[np.ndarray] = None        # 8-d
    
    # 融合特征
    fused_feature: Optional[np.ndarray] = None
    
    def __post_init__(self):
        """验证数据类型"""
        if self.body_bbox is not None:
            self.body_bbox = np.asarray(self.body_bbox, dtype=np.float32)
        if self.face_bbox is not None:
            self.face_bbox = np.asarray(self.face_bbox, dtype=np.float32)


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
    last_bbox: Optional[np.ndarray] = None
    kalman: Optional['KalmanBoxTracker'] = None
    
    # 外观特征 (EMA平滑后)
    face_feature: Optional[np.ndarray] = None
    body_feature: Optional[np.ndarray] = None
    
    # 特征库
    face_gallery: List[np.ndarray] = field(default_factory=list)
    body_gallery: List[np.ndarray] = field(default_factory=list)
    face_gallery_quality: List[float] = field(default_factory=list)
    body_gallery_quality: List[float] = field(default_factory=list)
    
    # 置信度历史
    confidence_history: List[float] = field(default_factory=list)
    
    # 配置参数
    confirm_frames: int = 5
    confirm_threshold: float = 0.65
    max_face_gallery: int = 8
    max_body_gallery: int = 15
    ema_alpha: float = 0.85
    face_update_quality: float = 0.75
    body_update_quality: float = 0.60


@dataclass
class TrackOutput:
    """输出结果"""
    track_id: int
    bbox: np.ndarray       # [x1, y1, x2, y2]
    confidence: float
    state: str
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            'track_id': self.track_id,
            'bbox': self.bbox.tolist(),
            'confidence': self.confidence,
            'state': self.state
        }


@dataclass
class FaceDetection:
    """人脸检测结果"""
    bbox: np.ndarray           # [x1, y1, x2, y2]
    confidence: float
    landmarks: Optional[np.ndarray] = None  # 5点关键点


@dataclass
class BodyDetection:
    """人体检测结果"""
    bbox: np.ndarray           # [x1, y1, x2, y2]
    confidence: float
