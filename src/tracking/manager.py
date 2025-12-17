"""轨迹管理器模块"""
from typing import List, Tuple, Optional, Dict, Any
import numpy as np

from src.data_types import Detection, TrackState, TrackOutput
from src.tracking.track import TrackObject
from src.tracking.matching import CascadeMatcher


class TrackManager:
    """
    轨迹管理器
    
    负责:
    - 轨迹创建、更新、删除
    - 级联匹配调度
    - 丢失恢复
    - ID分配
    """
    
    def __init__(
        self,
        # 级联匹配配置
        level1_face_threshold: float = 0.30,
        level1_min_face_quality: float = 0.7,
        level2_cost_threshold: float = 0.50,
        level3_cost_threshold: float = 0.70,
        gating_threshold: float = 9.488,
        # 轨迹管理配置
        confirm_frames: int = 5,
        confirm_threshold: float = 0.65,
        tentative_max_age: int = 3,
        lost_max_age: int = 30,
        # 外观库配置
        max_face_gallery: int = 8,
        max_body_gallery: int = 15,
        ema_alpha: float = 0.85,
        face_update_quality: float = 0.75,
        body_update_quality: float = 0.60,
        # 丢失恢复
        short_term_frames: int = 15,
        reid_recovery_threshold: float = 0.5,
        # ID分配
        start_id: int = 1,
    ):
        """
        初始化轨迹管理器
        
        Args:
            level1_face_threshold: Level1人脸距离阈值
            level1_min_face_quality: Level1最低人脸质量
            level2_cost_threshold: Level2代价阈值
            level3_cost_threshold: Level3代价阈值
            gating_threshold: 马氏距离门控阈值
            confirm_frames: 确认所需帧数
            confirm_threshold: 确认置信度阈值
            tentative_max_age: TENTATIVE最大存活帧数
            lost_max_age: LOST最大存活帧数
            max_face_gallery: 人脸特征库最大容量
            max_body_gallery: 人体特征库最大容量
            ema_alpha: EMA更新系数
            face_update_quality: 人脸更新质量阈值
            body_update_quality: 人体更新质量阈值
            short_term_frames: 短期丢失帧数
            reid_recovery_threshold: ReID恢复阈值
            start_id: 起始ID
        """
        # 级联匹配器
        self.matcher = CascadeMatcher(
            level1_face_threshold=level1_face_threshold,
            level1_min_face_quality=level1_min_face_quality,
            level2_cost_threshold=level2_cost_threshold,
            level3_cost_threshold=level3_cost_threshold,
            gating_threshold=gating_threshold,
        )
        
        # 配置
        self.confirm_frames = confirm_frames
        self.confirm_threshold = confirm_threshold
        self.tentative_max_age = tentative_max_age
        self.lost_max_age = lost_max_age
        self.max_face_gallery = max_face_gallery
        self.max_body_gallery = max_body_gallery
        self.ema_alpha = ema_alpha
        self.face_update_quality = face_update_quality
        self.body_update_quality = body_update_quality
        self.short_term_frames = short_term_frames
        self.reid_recovery_threshold = reid_recovery_threshold
        
        # 状态
        self.tracks: List[TrackObject] = []
        self.next_id = start_id
    
    def update(
        self,
        detections: List[Detection],
        frame_id: int,
        has_deep_features: bool = True
    ) -> List[TrackObject]:
        """
        更新轨迹
        
        Args:
            detections: 检测列表
            frame_id: 当前帧ID
            has_deep_features: 是否有深度特征
            
        Returns:
            活跃轨迹列表
        """
        # Step 1: 所有轨迹预测
        for track in self.tracks:
            track.predict()
        
        # Step 2: 级联匹配
        matches, unmatched_tracks, unmatched_dets = self.matcher.match(
            self.tracks, detections
        )
        
        # Step 3: 更新匹配的轨迹
        for track_idx, det_idx in matches:
            track = self.tracks[track_idx]
            det = detections[det_idx]
            
            confidence = self._compute_confidence(track, det)
            track.update(det, confidence, has_deep_features)
        
        # Step 4: 处理未匹配轨迹
        for track_idx in unmatched_tracks:
            track = self.tracks[track_idx]
            track.mark_missed()
            
            # 长期丢失尝试全局ReID
            if (track.time_since_update > self.short_term_frames and
                track.state == TrackState.LOST and
                has_deep_features):
                self._try_global_reid_recovery(
                    track, detections, unmatched_dets
                )
        
        # Step 5: 创建新轨迹
        for det_idx in unmatched_dets:
            new_track = TrackObject(
                track_id=self.next_id,
                detection=detections[det_idx],
                frame_id=frame_id,
                confirm_frames=self.confirm_frames,
                confirm_threshold=self.confirm_threshold,
                max_face_gallery=self.max_face_gallery,
                max_body_gallery=self.max_body_gallery,
                ema_alpha=self.ema_alpha,
                face_update_quality=self.face_update_quality,
                body_update_quality=self.body_update_quality,
            )
            self.next_id += 1
            self.tracks.append(new_track)
        
        # Step 6: 删除过期轨迹
        self.tracks = [
            t for t in self.tracks
            if not t.should_delete(self.tentative_max_age, self.lost_max_age)
        ]
        
        # 返回活跃轨迹
        return [
            t for t in self.tracks
            if t.state in [TrackState.CONFIRMED, TrackState.LOST]
        ]
    
    def _compute_confidence(self, track: TrackObject, det: Detection) -> float:
        """计算匹配置信度"""
        scores = []
        weights = []
        
        # 人脸相似度
        if track.face_feature is not None and det.face_embedding is not None:
            face_sim = np.dot(track.face_feature, det.face_embedding)
            scores.append(face_sim * det.face_quality)
            weights.append(det.face_quality)
        
        # ReID相似度
        if track.body_feature is not None and det.body_embedding is not None:
            reid_sim = np.dot(track.body_feature, det.body_embedding)
            scores.append(reid_sim * det.body_quality)
            weights.append(det.body_quality)
        
        # 运动一致性
        if track.kalman is not None:
            motion_score = track.kalman.motion_confidence(det.body_bbox)
            scores.append(motion_score)
            weights.append(1.0)
        
        if sum(weights) > 0:
            return sum(scores) / sum(weights)
        return 0.5
    
    def _try_global_reid_recovery(
        self,
        track: TrackObject,
        detections: List[Detection],
        unmatched_dets: List[int]
    ) -> None:
        """全局ReID恢复"""
        if not unmatched_dets or track.body_feature is None:
            return
        
        best_idx = None
        best_sim = self.reid_recovery_threshold
        
        for det_idx in list(unmatched_dets):
            det = detections[det_idx]
            if det.body_embedding is None:
                continue
            
            sim = np.dot(track.body_feature, det.body_embedding)
            
            # 人脸辅助验证
            if track.face_feature is not None and det.face_embedding is not None:
                face_sim = np.dot(track.face_feature, det.face_embedding)
                sim = 0.6 * sim + 0.4 * face_sim
            
            if sim > best_sim:
                best_sim = sim
                best_idx = det_idx
        
        if best_idx is not None:
            track.recover(detections[best_idx], best_sim)
            unmatched_dets.remove(best_idx)
    
    def get_outputs(self) -> List[TrackOutput]:
        """
        获取输出结果
        
        Returns:
            输出列表
        """
        outputs = []
        for track in self.tracks:
            if track.state == TrackState.CONFIRMED:
                outputs.append(TrackOutput(
                    track_id=track.track_id,
                    bbox=track.last_bbox.copy(),
                    confidence=track.get_confidence(),
                    state=track.state.name
                ))
        return outputs
    
    def reset(self) -> None:
        """重置管理器"""
        self.tracks.clear()
        self.next_id = 1
