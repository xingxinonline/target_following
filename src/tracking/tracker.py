"""
多模态轨迹管理器 (Layer 6)

负责:
- 轨迹状态机: TENTATIVE → CONFIRMED → LOST → DELETE
- 外观库管理: 人脸库 (8个) + 人体库 (15个)
- 丢失恢复: 短期 Kalman 预测，长期全局 ReID
"""

from enum import Enum
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
import numpy as np

from src.tracking.kalman import KalmanBoxTracker
from src.tracking.cascade_matcher import CascadeMatcher


class TrackState(Enum):
    """轨迹状态"""
    TENTATIVE = 1   # 待确认
    CONFIRMED = 2   # 已确认
    LOST = 3        # 丢失


@dataclass
class AppearanceGallery:
    """外观库"""
    max_face_size: int = 8
    max_body_size: int = 15
    ema_alpha: float = 0.85
    quality_threshold: float = 0.75
    
    face_embeddings: List[np.ndarray] = field(default_factory=list)
    face_qualities: List[float] = field(default_factory=list)
    body_embeddings: List[np.ndarray] = field(default_factory=list)
    body_qualities: List[float] = field(default_factory=list)
    
    # EMA 平滑的特征
    face_ema: Optional[np.ndarray] = None
    body_ema: Optional[np.ndarray] = None
    
    def update_face(self, embedding: np.ndarray, quality: float):
        """更新人脸外观库"""
        if quality < self.quality_threshold:
            return
            
        # 更新 EMA
        if self.face_ema is None:
            self.face_ema = embedding.copy()
        else:
            self.face_ema = self.ema_alpha * self.face_ema + (1 - self.ema_alpha) * embedding
            
        # 添加到库
        self.face_embeddings.append(embedding)
        self.face_qualities.append(quality)
        
        # 保持大小限制
        if len(self.face_embeddings) > self.max_face_size:
            # 移除质量最低的
            min_idx = np.argmin(self.face_qualities)
            self.face_embeddings.pop(min_idx)
            self.face_qualities.pop(min_idx)
    
    def update_body(self, embedding: np.ndarray, quality: float):
        """更新人体外观库"""
        # 更新 EMA
        if self.body_ema is None:
            self.body_ema = embedding.copy()
        else:
            self.body_ema = self.ema_alpha * self.body_ema + (1 - self.ema_alpha) * embedding
            
        # 添加到库
        self.body_embeddings.append(embedding)
        self.body_qualities.append(quality)
        
        # 保持大小限制
        if len(self.body_embeddings) > self.max_body_size:
            # 移除最旧的
            self.body_embeddings.pop(0)
            self.body_qualities.pop(0)
    
    def get_face_feature(self) -> Optional[np.ndarray]:
        """获取人脸特征（EMA 平滑）"""
        return self.face_ema
    
    def get_body_feature(self) -> Optional[np.ndarray]:
        """获取人体特征（EMA 平滑）"""
        return self.body_ema


@dataclass
class Track:
    """单个轨迹"""
    track_id: int
    kalman: KalmanBoxTracker
    state: TrackState
    gallery: AppearanceGallery
    
    # 状态计数器
    hits: int = 0
    age: int = 0
    time_since_update: int = 0
    
    # 置信度
    confidence: float = 0.0
    confidence_ema: float = 0.0
    
    # 质量分数
    face_quality: float = 0.0
    body_quality: float = 0.0
    
    def __post_init__(self):
        self.confidence_ema = self.confidence


class MultiModalTracker:
    """多模态目标追踪器"""
    
    def __init__(
        self,
        # 级联匹配参数
        face_quality_threshold: float = 0.7,
        face_cosine_threshold: float = 0.70,
        reid_cosine_threshold: float = 0.60,
        max_cost: float = 0.7,
        # 确认参数
        confirm_threshold: float = 0.65,
        confirm_frames: int = 5,
        # 丢失处理参数
        short_term_frames: int = 15,
        long_term_frames: int = 30,
        # 外观库参数
        face_gallery_size: int = 8,
        body_gallery_size: int = 15,
        ema_alpha: float = 0.85,
        quality_update_threshold: float = 0.75,
        # EMA 平滑
        confidence_ema_alpha: float = 0.8
    ):
        """
        初始化多模态追踪器。
        
        Args:
            face_quality_threshold: Level 1 人脸质量阈值
            face_cosine_threshold: Level 1 人脸余弦相似度阈值
            reid_cosine_threshold: Level 2 ReID 余弦相似度阈值
            max_cost: Level 2 匈牙利算法最大代价
            confirm_threshold: 身份确认置信度阈值
            confirm_frames: 确认所需连续帧数
            short_term_frames: 短期丢失帧数（Kalman 预测）
            long_term_frames: 长期丢失帧数（删除）
            face_gallery_size: 人脸外观库大小
            body_gallery_size: 人体外观库大小
            ema_alpha: 外观更新 EMA 系数
            quality_update_threshold: 质量门控更新阈值
            confidence_ema_alpha: 置信度 EMA 系数
        """
        self.cascade_matcher = CascadeMatcher(
            face_quality_threshold=face_quality_threshold,
            face_cosine_threshold=face_cosine_threshold,
            reid_cosine_threshold=reid_cosine_threshold,
            max_cost=max_cost
        )
        
        self.confirm_threshold = confirm_threshold
        self.confirm_frames = confirm_frames
        self.short_term_frames = short_term_frames
        self.long_term_frames = long_term_frames
        
        self.face_gallery_size = face_gallery_size
        self.body_gallery_size = body_gallery_size
        self.ema_alpha = ema_alpha
        self.quality_update_threshold = quality_update_threshold
        self.confidence_ema_alpha = confidence_ema_alpha
        
        # 轨迹列表
        self.tracks: List[Track] = []
        self.next_id = 1
        self.frame_count = 0
        
    def update(
        self,
        detections: List[Dict[str, Any]],
        face_features: List[Optional[np.ndarray]],
        body_features: List[Optional[np.ndarray]],
        face_qualities: List[float],
        body_qualities: List[float],
        weights: Optional[Dict[str, float]] = None
    ) -> List[Dict[str, Any]]:
        """
        更新追踪器。
        
        Args:
            detections: 检测列表，每个检测包含 {'bbox': [x1,y1,x2,y2], 'score': float}
            face_features: 人脸特征列表
            body_features: 人体特征列表
            face_qualities: 人脸质量分数列表
            body_qualities: 人体质量分数列表
            weights: 可选的自适应权重
            
        Returns:
            追踪结果列表
        """
        self.frame_count += 1
        
        if weights is None:
            weights = {'face': 0.35, 'reid': 0.40, 'motion': 0.25}
        
        # 提取边界框
        det_bboxes = np.array([d['bbox'] for d in detections]) if detections else np.empty((0, 4))
        
        # =============================================
        # Step 1: 预测所有轨迹
        # =============================================
        for track in self.tracks:
            track.kalman.predict()
        
        # 获取轨迹特征和边界框
        track_bboxes = np.array([t.kalman.get_state() for t in self.tracks]) if self.tracks else np.empty((0, 4))
        track_face_features = [t.gallery.get_face_feature() for t in self.tracks]
        track_body_features = [t.gallery.get_body_feature() for t in self.tracks]
        track_face_qualities = [t.face_quality for t in self.tracks]
        
        # 计算运动代价（马氏距离）
        motion_costs = self._compute_motion_costs(det_bboxes)
        
        # =============================================
        # Step 2: 级联匹配
        # =============================================
        matches, tentative_indices, unmatched_tracks, unmatched_dets = self.cascade_matcher.match(
            self.tracks,
            detections,
            track_face_features,
            face_features,
            track_face_qualities,
            face_qualities,
            track_body_features,
            body_features,
            track_bboxes,
            det_bboxes,
            weights,
            motion_costs
        )
        
        # =============================================
        # Step 3: 更新匹配的轨迹
        # =============================================
        for track_idx, det_idx in matches:
            self._update_track(
                track_idx,
                detections[det_idx],
                face_features[det_idx],
                body_features[det_idx],
                face_qualities[det_idx],
                body_qualities[det_idx],
                is_tentative=(track_idx in tentative_indices)
            )
        
        # =============================================
        # Step 4: 处理未匹配的轨迹
        # =============================================
        for track_idx in unmatched_tracks:
            self._mark_lost(track_idx)
        
        # =============================================
        # Step 5: 为未匹配的检测创建新轨迹
        # =============================================
        for det_idx in unmatched_dets:
            self._create_track(
                detections[det_idx],
                face_features[det_idx],
                body_features[det_idx],
                face_qualities[det_idx],
                body_qualities[det_idx]
            )
        
        # =============================================
        # Step 6: 删除过期轨迹
        # =============================================
        self._remove_dead_tracks()
        
        # =============================================
        # Step 7: 返回追踪结果
        # =============================================
        return self._get_output()
    
    def _compute_motion_costs(self, det_bboxes: np.ndarray) -> np.ndarray:
        """计算运动代价矩阵（马氏距离）"""
        n_tracks = len(self.tracks)
        n_dets = len(det_bboxes)
        
        if n_tracks == 0 or n_dets == 0:
            return np.zeros((n_tracks, n_dets))
        
        costs = np.zeros((n_tracks, n_dets))
        for i, track in enumerate(self.tracks):
            for j, det_bbox in enumerate(det_bboxes):
                # 使用马氏距离
                d2 = track.kalman.mahalanobis_distance(det_bbox)
                # 归一化到 [0, 1]
                costs[i, j] = min(d2 / 9.488, 1.0)  # 使用门控阈值归一化
                
        return costs
    
    def _update_track(
        self,
        track_idx: int,
        detection: Dict,
        face_feature: Optional[np.ndarray],
        body_feature: Optional[np.ndarray],
        face_quality: float,
        body_quality: float,
        is_tentative: bool
    ):
        """更新轨迹"""
        track = self.tracks[track_idx]
        
        # 更新 Kalman
        track.kalman.update(np.array(detection['bbox']))
        
        # 更新外观库
        if face_feature is not None:
            track.gallery.update_face(face_feature, face_quality)
        if body_feature is not None:
            track.gallery.update_body(body_feature, body_quality)
        
        # 更新质量分数
        track.face_quality = face_quality
        track.body_quality = body_quality
        
        # 更新置信度
        score = detection.get('score', 1.0)
        track.confidence = score
        track.confidence_ema = (
            self.confidence_ema_alpha * track.confidence_ema +
            (1 - self.confidence_ema_alpha) * score
        )
        
        # 更新计数器
        track.hits += 1
        track.age += 1
        track.time_since_update = 0
        
        # 状态转换
        if track.state == TrackState.TENTATIVE:
            if (track.hits >= self.confirm_frames and 
                track.confidence_ema >= self.confirm_threshold and
                not is_tentative):
                track.state = TrackState.CONFIRMED
        elif track.state == TrackState.LOST:
            track.state = TrackState.CONFIRMED
    
    def _mark_lost(self, track_idx: int):
        """标记轨迹为丢失"""
        track = self.tracks[track_idx]
        track.time_since_update += 1
        track.age += 1
        
        if track.state == TrackState.CONFIRMED:
            if track.time_since_update > self.short_term_frames:
                track.state = TrackState.LOST
    
    def _create_track(
        self,
        detection: Dict,
        face_feature: Optional[np.ndarray],
        body_feature: Optional[np.ndarray],
        face_quality: float,
        body_quality: float
    ):
        """创建新轨迹"""
        bbox = np.array(detection['bbox'])
        score = detection.get('score', 1.0)
        
        # 创建 Kalman 滤波器
        kalman = KalmanBoxTracker(bbox)
        
        # 创建外观库
        gallery = AppearanceGallery(
            max_face_size=self.face_gallery_size,
            max_body_size=self.body_gallery_size,
            ema_alpha=self.ema_alpha,
            quality_threshold=self.quality_update_threshold
        )
        
        if face_feature is not None:
            gallery.update_face(face_feature, face_quality)
        if body_feature is not None:
            gallery.update_body(body_feature, body_quality)
        
        # 创建轨迹
        track = Track(
            track_id=self.next_id,
            kalman=kalman,
            state=TrackState.TENTATIVE,
            gallery=gallery,
            hits=1,
            age=1,
            time_since_update=0,
            confidence=score,
            face_quality=face_quality,
            body_quality=body_quality
        )
        
        self.tracks.append(track)
        self.next_id += 1
    
    def _remove_dead_tracks(self):
        """移除过期轨迹"""
        self.tracks = [
            t for t in self.tracks
            if not (
                # 删除长期丢失的轨迹
                t.time_since_update > self.long_term_frames or
                # 删除未确认且丢失的 Tentative 轨迹
                (t.state == TrackState.TENTATIVE and t.time_since_update > 2)
            )
        ]
    
    def _get_output(self) -> List[Dict[str, Any]]:
        """获取输出结果"""
        results = []
        
        for track in self.tracks:
            # 只输出已确认的轨迹
            if track.state != TrackState.CONFIRMED:
                continue
                
            bbox = track.kalman.get_state()
            
            results.append({
                'track_id': track.track_id,
                'bbox': bbox.tolist(),
                'confidence': track.confidence_ema,
                'state': track.state.name,
                'face_quality': track.face_quality,
                'body_quality': track.body_quality,
                'age': track.age,
                'hits': track.hits
            })
            
        return results
    
    def get_all_tracks(self) -> List[Dict[str, Any]]:
        """获取所有轨迹（包括未确认的）"""
        results = []
        
        for track in self.tracks:
            bbox = track.kalman.get_state()
            
            results.append({
                'track_id': track.track_id,
                'bbox': bbox.tolist(),
                'confidence': track.confidence_ema,
                'state': track.state.name,
                'face_quality': track.face_quality,
                'body_quality': track.body_quality,
                'age': track.age,
                'hits': track.hits,
                'time_since_update': track.time_since_update
            })
            
        return results
