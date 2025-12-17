"""轨迹对象模块"""
from typing import List, Optional
import numpy as np

from src.data_types import Track, TrackState, Detection
from src.tracking.kalman import KalmanBoxTracker


class TrackObject(Track):
    """
    扩展的轨迹对象，包含生命周期管理方法
    """
    
    def __init__(
        self,
        track_id: int,
        detection: Detection,
        frame_id: int,
        confirm_frames: int = 5,
        confirm_threshold: float = 0.65,
        max_face_gallery: int = 8,
        max_body_gallery: int = 15,
        ema_alpha: float = 0.85,
        face_update_quality: float = 0.75,
        body_update_quality: float = 0.60,
    ):
        """
        初始化轨迹对象
        
        Args:
            track_id: 轨迹ID
            detection: 初始检测
            frame_id: 当前帧ID
            confirm_frames: 确认所需帧数
            confirm_threshold: 确认置信度阈值
            max_face_gallery: 人脸特征库最大容量
            max_body_gallery: 人体特征库最大容量
            ema_alpha: EMA更新系数
            face_update_quality: 人脸更新质量阈值
            body_update_quality: 人体更新质量阈值
        """
        super().__init__(
            track_id=track_id,
            confirm_frames=confirm_frames,
            confirm_threshold=confirm_threshold,
            max_face_gallery=max_face_gallery,
            max_body_gallery=max_body_gallery,
            ema_alpha=ema_alpha,
            face_update_quality=face_update_quality,
            body_update_quality=body_update_quality,
        )
        
        self.start_frame = frame_id
        
        # 初始化Kalman滤波器
        self.last_bbox = detection.body_bbox.copy()
        self.kalman = KalmanBoxTracker(detection.body_bbox)
        
        # 初始化特征
        self._init_features(detection)
    
    def _init_features(self, detection: Detection) -> None:
        """初始化特征"""
        # 人脸特征
        if detection.face_embedding is not None:
            self.face_feature = detection.face_embedding.copy()
            self.face_gallery.append(detection.face_embedding.copy())
            self.face_gallery_quality.append(detection.face_quality)
        
        # 人体特征
        if detection.body_embedding is not None:
            self.body_feature = detection.body_embedding.copy()
            self.body_gallery.append(detection.body_embedding.copy())
            self.body_gallery_quality.append(detection.body_quality)
    
    def predict(self) -> np.ndarray:
        """
        预测下一帧位置
        
        Returns:
            预测的边界框
        """
        if self.kalman is not None:
            self.last_bbox = self.kalman.predict()
        return self.last_bbox
    
    def update(
        self,
        detection: Detection,
        confidence: float,
        has_deep_features: bool = True
    ) -> None:
        """
        用检测结果更新轨迹
        
        Args:
            detection: 检测结果
            confidence: 匹配置信度
            has_deep_features: 是否有深度特征
        """
        self.hits += 1
        self.age += 1
        self.time_since_update = 0
        self.consecutive_hits += 1
        
        # 更新Kalman
        if self.kalman is not None:
            self.last_bbox = self.kalman.update(detection.body_bbox)
        else:
            self.last_bbox = detection.body_bbox.copy()
        
        # 更新置信度历史
        self.confidence_history.append(confidence)
        if len(self.confidence_history) > 30:
            self.confidence_history.pop(0)
        
        # 更新特征 (仅在有深度特征时)
        if has_deep_features:
            self._update_features(detection)
        
        # 状态转换检查
        self._check_state_transition(confidence)
    
    def _update_features(self, detection: Detection) -> None:
        """更新特征库"""
        # 人脸特征更新
        if (detection.face_embedding is not None and
            detection.face_quality >= self.face_update_quality):
            
            # EMA更新主特征
            if self.face_feature is not None:
                self.face_feature = (
                    self.ema_alpha * self.face_feature +
                    (1 - self.ema_alpha) * detection.face_embedding
                )
                # 重新归一化
                norm = np.linalg.norm(self.face_feature)
                if norm > 0:
                    self.face_feature = self.face_feature / norm
            else:
                self.face_feature = detection.face_embedding.copy()
            
            # 更新库
            self._update_gallery(
                detection.face_embedding,
                detection.face_quality,
                self.face_gallery,
                self.face_gallery_quality,
                self.max_face_gallery
            )
        
        # 人体特征更新
        if (detection.body_embedding is not None and
            detection.body_quality >= self.body_update_quality):
            
            # EMA更新主特征
            if self.body_feature is not None:
                self.body_feature = (
                    self.ema_alpha * self.body_feature +
                    (1 - self.ema_alpha) * detection.body_embedding
                )
                norm = np.linalg.norm(self.body_feature)
                if norm > 0:
                    self.body_feature = self.body_feature / norm
            else:
                self.body_feature = detection.body_embedding.copy()
            
            # 更新库
            self._update_gallery(
                detection.body_embedding,
                detection.body_quality,
                self.body_gallery,
                self.body_gallery_quality,
                self.max_body_gallery
            )
    
    def _update_gallery(
        self,
        embedding: np.ndarray,
        quality: float,
        gallery: List[np.ndarray],
        gallery_quality: List[float],
        max_size: int
    ) -> None:
        """更新特征库"""
        if len(gallery) < max_size:
            gallery.append(embedding.copy())
            gallery_quality.append(quality)
        else:
            # 替换质量最低的
            min_idx = np.argmin(gallery_quality)
            if quality > gallery_quality[min_idx]:
                gallery[min_idx] = embedding.copy()
                gallery_quality[min_idx] = quality
    
    def _check_state_transition(self, confidence: float) -> None:
        """检查状态转换"""
        if self.state == TrackState.TENTATIVE:
            # TENTATIVE -> CONFIRMED
            if (self.consecutive_hits >= self.confirm_frames and
                self._average_confidence() >= self.confirm_threshold):
                self.state = TrackState.CONFIRMED
        
        elif self.state == TrackState.LOST:
            # LOST -> CONFIRMED (恢复)
            self.state = TrackState.CONFIRMED
            self.consecutive_hits = 1
    
    def _average_confidence(self) -> float:
        """计算平均置信度"""
        if not self.confidence_history:
            return 0.0
        return np.mean(self.confidence_history[-self.confirm_frames:])
    
    def mark_missed(self) -> None:
        """标记为未匹配"""
        self.age += 1
        self.time_since_update += 1
        self.consecutive_hits = 0
        
        if self.state == TrackState.CONFIRMED:
            self.state = TrackState.LOST
    
    def should_delete(
        self,
        tentative_max_age: int = 3,
        lost_max_age: int = 30
    ) -> bool:
        """
        检查是否应该删除
        
        Args:
            tentative_max_age: TENTATIVE状态最大存活帧数
            lost_max_age: LOST状态最大存活帧数
            
        Returns:
            是否应该删除
        """
        if self.state == TrackState.TENTATIVE:
            return self.time_since_update > tentative_max_age
        elif self.state == TrackState.LOST:
            return self.time_since_update > lost_max_age
        return False
    
    def recover(self, detection: Detection, confidence: float) -> None:
        """
        恢复轨迹
        
        Args:
            detection: 检测结果
            confidence: 匹配置信度
        """
        self.state = TrackState.CONFIRMED
        self.update(detection, confidence, has_deep_features=True)
    
    def get_confidence(self) -> float:
        """获取当前置信度"""
        if not self.confidence_history:
            return 0.5
        return self.confidence_history[-1]
