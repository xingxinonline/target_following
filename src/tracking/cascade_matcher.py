"""
三级级联匹配器

Level 1: 高置信人脸匹配
Level 2: 多特征联合匹配 (Hungarian)
Level 3: 宽松匹配 → Tentative 状态
"""

from typing import List, Tuple, Dict, Optional
import numpy as np

from src.tracking.hungarian import HungarianMatcher, build_cost_matrix
from src.tracking.kalman import iou_batch


class CascadeMatcher:
    """三级级联匹配器"""
    
    def __init__(
        self,
        face_quality_threshold: float = 0.7,
        face_cosine_threshold: float = 0.70,
        reid_cosine_threshold: float = 0.60,
        loose_cosine_threshold: float = 0.50,
        max_cost: float = 0.7
    ):
        """
        初始化级联匹配器。
        
        Args:
            face_quality_threshold: Level 1 人脸质量阈值
            face_cosine_threshold: Level 1 人脸余弦相似度阈值
            reid_cosine_threshold: Level 2 ReID 余弦相似度阈值
            loose_cosine_threshold: Level 3 宽松匹配阈值
            max_cost: Level 2 匈牙利算法最大代价
        """
        self.face_quality_threshold = face_quality_threshold
        self.face_cosine_threshold = face_cosine_threshold
        self.reid_cosine_threshold = reid_cosine_threshold
        self.loose_cosine_threshold = loose_cosine_threshold
        
        self.hungarian = HungarianMatcher(max_cost=max_cost)
        
    def match(
        self,
        tracks: List,
        detections: List,
        track_face_features: List[Optional[np.ndarray]],
        det_face_features: List[Optional[np.ndarray]],
        track_face_qualities: List[float],
        det_face_qualities: List[float],
        track_body_features: List[Optional[np.ndarray]],
        det_body_features: List[Optional[np.ndarray]],
        track_bboxes: np.ndarray,
        det_bboxes: np.ndarray,
        weights: Dict[str, float],
        motion_costs: Optional[np.ndarray] = None
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int], List[int]]:
        """
        执行三级级联匹配。
        
        Args:
            tracks: 轨迹列表
            detections: 检测列表
            track_face_features: 轨迹人脸特征
            det_face_features: 检测人脸特征
            track_face_qualities: 轨迹人脸质量分数
            det_face_qualities: 检测人脸质量分数
            track_body_features: 轨迹人体特征
            det_body_features: 检测人体特征
            track_bboxes: 轨迹边界框
            det_bboxes: 检测边界框
            weights: 特征权重
            motion_costs: 运动代价矩阵（可选）
            
        Returns:
            - confirmed_matches: 确认的匹配 [(track_idx, det_idx), ...]
            - tentative_matches_tracks: 需要确认的轨迹索引
            - unmatched_tracks: 未匹配的轨迹索引
            - unmatched_detections: 未匹配的检测索引
        """
        n_tracks = len(tracks)
        n_dets = len(detections)
        
        if n_tracks == 0:
            return [], [], [], list(range(n_dets))
        if n_dets == 0:
            return [], [], list(range(n_tracks)), []
        
        confirmed_matches = []
        tentative_matches = []
        remaining_tracks = set(range(n_tracks))
        remaining_dets = set(range(n_dets))
        
        # =============================================
        # Level 1: 高置信人脸匹配
        # =============================================
        level1_matches, remaining_tracks, remaining_dets = self._level1_face_matching(
            track_face_features,
            det_face_features,
            track_face_qualities,
            det_face_qualities,
            remaining_tracks,
            remaining_dets
        )
        confirmed_matches.extend(level1_matches)
        
        # =============================================
        # Level 2: 多特征联合匹配
        # =============================================
        if remaining_tracks and remaining_dets:
            level2_matches, remaining_tracks, remaining_dets = self._level2_hungarian_matching(
                track_body_features,
                det_body_features,
                track_face_features,
                det_face_features,
                track_bboxes,
                det_bboxes,
                weights,
                motion_costs,
                list(remaining_tracks),
                list(remaining_dets)
            )
            confirmed_matches.extend(level2_matches)
            remaining_tracks = set(remaining_tracks)
            remaining_dets = set(remaining_dets)
        
        # =============================================
        # Level 3: 宽松匹配 (Tentative)
        # =============================================
        if remaining_tracks and remaining_dets:
            level3_matches, remaining_tracks, remaining_dets = self._level3_loose_matching(
                track_body_features,
                det_body_features,
                track_bboxes,
                det_bboxes,
                list(remaining_tracks),
                list(remaining_dets)
            )
            tentative_matches.extend(level3_matches)
            remaining_tracks = set(remaining_tracks)
            remaining_dets = set(remaining_dets)
        
        # 提取 tentative 匹配的轨迹索引
        tentative_track_indices = [m[0] for m in tentative_matches]
        confirmed_matches.extend(tentative_matches)
        
        return (
            confirmed_matches,
            tentative_track_indices,
            list(remaining_tracks),
            list(remaining_dets)
        )
    
    def _level1_face_matching(
        self,
        track_face_features: List[Optional[np.ndarray]],
        det_face_features: List[Optional[np.ndarray]],
        track_face_qualities: List[float],
        det_face_qualities: List[float],
        remaining_tracks: set,
        remaining_dets: set
    ) -> Tuple[List[Tuple[int, int]], set, set]:
        """
        Level 1: 高置信人脸匹配。
        
        条件: face_quality ≥ 0.7, cosine_sim ≥ 0.70
        """
        matches = []
        
        # 筛选高质量人脸的轨迹和检测
        high_quality_tracks = [
            i for i in remaining_tracks
            if track_face_qualities[i] >= self.face_quality_threshold
            and track_face_features[i] is not None
        ]
        high_quality_dets = [
            j for j in remaining_dets
            if det_face_qualities[j] >= self.face_quality_threshold
            and det_face_features[j] is not None
        ]
        
        if not high_quality_tracks or not high_quality_dets:
            return matches, remaining_tracks, remaining_dets
        
        # 计算人脸相似度矩阵
        sim_matrix = np.zeros((len(high_quality_tracks), len(high_quality_dets)))
        for i, t_idx in enumerate(high_quality_tracks):
            t_feat = track_face_features[t_idx]
            for j, d_idx in enumerate(high_quality_dets):
                d_feat = det_face_features[d_idx]
                sim_matrix[i, j] = np.dot(t_feat, d_feat)
        
        # 贪婪匹配（优先匹配最高相似度）
        matched_tracks = set()
        matched_dets = set()
        
        while True:
            max_sim = sim_matrix.max()
            if max_sim < self.face_cosine_threshold:
                break
                
            i, j = np.unravel_index(sim_matrix.argmax(), sim_matrix.shape)
            t_idx = high_quality_tracks[i]
            d_idx = high_quality_dets[j]
            
            matches.append((t_idx, d_idx))
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            
            # 标记为已匹配
            sim_matrix[i, :] = -1
            sim_matrix[:, j] = -1
        
        remaining_tracks = remaining_tracks - matched_tracks
        remaining_dets = remaining_dets - matched_dets
        
        return matches, remaining_tracks, remaining_dets
    
    def _level2_hungarian_matching(
        self,
        track_body_features: List[Optional[np.ndarray]],
        det_body_features: List[Optional[np.ndarray]],
        track_face_features: List[Optional[np.ndarray]],
        det_face_features: List[Optional[np.ndarray]],
        track_bboxes: np.ndarray,
        det_bboxes: np.ndarray,
        weights: Dict[str, float],
        motion_costs: Optional[np.ndarray],
        remaining_track_indices: List[int],
        remaining_det_indices: List[int]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Level 2: 多特征联合匹配。
        
        使用匈牙利算法最小化代价矩阵。
        C = w_face × d_face + w_reid × d_reid + w_motion × d_motion
        """
        if not remaining_track_indices or not remaining_det_indices:
            return [], remaining_track_indices, remaining_det_indices
        
        # 提取对应的特征
        sub_track_body = [track_body_features[i] for i in remaining_track_indices]
        sub_det_body = [det_body_features[j] for j in remaining_det_indices]
        sub_track_face = [track_face_features[i] for i in remaining_track_indices]
        sub_det_face = [det_face_features[j] for j in remaining_det_indices]
        sub_track_bboxes = track_bboxes[remaining_track_indices]
        sub_det_bboxes = det_bboxes[remaining_det_indices]
        
        # 提取运动代价子矩阵
        sub_motion_costs = None
        if motion_costs is not None:
            sub_motion_costs = motion_costs[np.ix_(remaining_track_indices, remaining_det_indices)]
        
        # 构建代价矩阵
        cost_matrix = build_cost_matrix(
            sub_track_body,
            sub_det_body,
            sub_track_bboxes,
            sub_det_bboxes,
            weights,
            face_features=(sub_track_face, sub_det_face),
            motion_costs=sub_motion_costs
        )
        
        # 匈牙利匹配
        matches, unmatched_t, unmatched_d = self.hungarian.match(cost_matrix)
        
        # 转换回原始索引
        global_matches = [
            (remaining_track_indices[m[0]], remaining_det_indices[m[1]])
            for m in matches
        ]
        global_unmatched_tracks = [remaining_track_indices[i] for i in unmatched_t]
        global_unmatched_dets = [remaining_det_indices[j] for j in unmatched_d]
        
        return global_matches, global_unmatched_tracks, global_unmatched_dets
    
    def _level3_loose_matching(
        self,
        track_body_features: List[Optional[np.ndarray]],
        det_body_features: List[Optional[np.ndarray]],
        track_bboxes: np.ndarray,
        det_bboxes: np.ndarray,
        remaining_track_indices: List[int],
        remaining_det_indices: List[int]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Level 3: 宽松匹配。
        
        降低阈值，匹配结果标记为 Tentative 状态。
        """
        if not remaining_track_indices or not remaining_det_indices:
            return [], remaining_track_indices, remaining_det_indices
        
        matches = []
        matched_tracks = set()
        matched_dets = set()
        
        # 使用 IoU + 宽松的特征相似度
        sub_track_bboxes = track_bboxes[remaining_track_indices]
        sub_det_bboxes = det_bboxes[remaining_det_indices]
        
        iou_matrix = iou_batch(sub_track_bboxes, sub_det_bboxes)
        
        # 计算特征相似度（如果可用）
        sim_matrix = np.zeros_like(iou_matrix)
        for i, t_idx in enumerate(remaining_track_indices):
            t_feat = track_body_features[t_idx]
            if t_feat is None:
                continue
            for j, d_idx in enumerate(remaining_det_indices):
                d_feat = det_body_features[d_idx]
                if d_feat is None:
                    continue
                sim_matrix[i, j] = np.dot(t_feat, d_feat)
        
        # 组合分数
        combined_score = 0.4 * iou_matrix + 0.6 * sim_matrix
        
        # 贪婪匹配
        for _ in range(min(len(remaining_track_indices), len(remaining_det_indices))):
            max_score = combined_score.max()
            if max_score < self.loose_cosine_threshold:
                break
                
            i, j = np.unravel_index(combined_score.argmax(), combined_score.shape)
            t_idx = remaining_track_indices[i]
            d_idx = remaining_det_indices[j]
            
            matches.append((t_idx, d_idx))
            matched_tracks.add(i)
            matched_dets.add(j)
            
            combined_score[i, :] = -1
            combined_score[:, j] = -1
        
        unmatched_tracks = [
            remaining_track_indices[i] 
            for i in range(len(remaining_track_indices)) 
            if i not in matched_tracks
        ]
        unmatched_dets = [
            remaining_det_indices[j] 
            for j in range(len(remaining_det_indices)) 
            if j not in matched_dets
        ]
        
        return matches, unmatched_tracks, unmatched_dets
