"""级联匹配模块"""
from typing import List, Tuple, Dict, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.data_types import Detection, Track, TrackState
from src.tracking.kalman import KalmanBoxTracker


class MahalanobisGating:
    """马氏距离门控"""
    
    def __init__(self, threshold: float = 9.488):
        """
        初始化门控
        
        Args:
            threshold: 马氏距离阈值 (χ² 95%, df=4)
        """
        self.threshold = threshold
    
    def check(self, track: Track, detection: Detection) -> bool:
        """
        检查轨迹和检测是否通过门控
        
        Args:
            track: 轨迹对象
            detection: 检测对象
            
        Returns:
            是否通过门控
        """
        if track.kalman is None:
            return True
        
        _, passed = track.kalman.gating_distance(
            detection.body_bbox,
            self.threshold
        )
        return passed


class CascadeMatcher:
    """
    三级级联匹配器
    
    Level 1: 高置信人脸匹配
    Level 2: 多特征联合匹配 (Hungarian)
    Level 3: 宽松匹配 → Tentative状态
    """
    
    def __init__(
        self,
        level1_face_threshold: float = 0.30,
        level1_min_face_quality: float = 0.7,
        level2_cost_threshold: float = 0.50,
        level3_cost_threshold: float = 0.70,
        gating_threshold: float = 9.488,
        adaptive_weights: Optional[Dict] = None,
    ):
        """
        初始化级联匹配器
        
        Args:
            level1_face_threshold: Level1人脸距离阈值
            level1_min_face_quality: Level1最低人脸质量
            level2_cost_threshold: Level2代价阈值
            level3_cost_threshold: Level3代价阈值
            gating_threshold: 马氏距离门控阈值
            adaptive_weights: 自适应权重配置
        """
        self.level1_face_threshold = level1_face_threshold
        self.level1_min_face_quality = level1_min_face_quality
        self.level2_cost_threshold = level2_cost_threshold
        self.level3_cost_threshold = level3_cost_threshold
        
        self.gating = MahalanobisGating(gating_threshold)
        
        # 自适应权重配置
        self.adaptive_weights = adaptive_weights or {
            'face_clear': {'face': 0.55, 'reid': 0.30, 'motion': 0.15},
            'face_poor': {'face': 0.15, 'reid': 0.55, 'motion': 0.30},
            'fast_motion': {'face': 0.20, 'reid': 0.30, 'motion': 0.50},
            'default': {'face': 0.35, 'reid': 0.40, 'motion': 0.25}
        }
    
    def match(
        self,
        tracks: List[Track],
        detections: List[Detection]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        三级级联匹配
        
        Args:
            tracks: 轨迹列表
            detections: 检测列表
            
        Returns:
            - matches: 匹配对列表 [(track_idx, det_idx), ...]
            - unmatched_tracks: 未匹配轨迹索引
            - unmatched_dets: 未匹配检测索引
        """
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))
        
        track_indices = list(range(len(tracks)))
        det_indices = list(range(len(detections)))
        matches = []
        
        # ========== Level 1: 高置信人脸 ==========
        l1_matches, track_indices, det_indices = self._level1_face_match(
            tracks, detections, track_indices, det_indices
        )
        matches.extend(l1_matches)
        
        # ========== Level 2: 多特征联合 ==========
        if track_indices and det_indices:
            l2_matches, track_indices, det_indices = self._level2_combined_match(
                tracks, detections, track_indices, det_indices
            )
            matches.extend(l2_matches)
        
        # ========== Level 3: 宽松匹配 ==========
        if track_indices and det_indices:
            l3_matches, track_indices, det_indices = self._level3_loose_match(
                tracks, detections, track_indices, det_indices
            )
            matches.extend(l3_matches)
        
        return matches, track_indices, det_indices
    
    def _level1_face_match(
        self,
        tracks: List[Track],
        detections: List[Detection],
        t_indices: List[int],
        d_indices: List[int]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Level 1: 仅高质量人脸匹配
        
        条件: face_quality ≥ 0.7, cosine_dist ≤ 0.30
        """
        matches = []
        remaining_t = []
        remaining_d = set(d_indices)
        
        for t_idx in t_indices:
            track = tracks[t_idx]
            
            # 轨迹需要有人脸特征
            if track.face_feature is None:
                remaining_t.append(t_idx)
                continue
            
            best_match = None
            best_dist = self.level1_face_threshold
            
            for d_idx in list(remaining_d):
                det = detections[d_idx]
                
                # 检测需要高质量人脸
                if det.face_embedding is None:
                    continue
                if det.face_quality < self.level1_min_face_quality:
                    continue
                
                # 门控检查
                if not self.gating.check(track, det):
                    continue
                
                # 余弦距离
                dist = 1 - np.dot(track.face_feature, det.face_embedding)
                if dist < best_dist:
                    best_dist = dist
                    best_match = d_idx
            
            if best_match is not None:
                matches.append((t_idx, best_match))
                remaining_d.remove(best_match)
            else:
                remaining_t.append(t_idx)
        
        return matches, remaining_t, list(remaining_d)
    
    def _level2_combined_match(
        self,
        tracks: List[Track],
        detections: List[Detection],
        t_indices: List[int],
        d_indices: List[int]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Level 2: 多特征联合匹配 (Hungarian算法)
        
        代价矩阵: C = w_face × d_face + w_reid × d_reid + w_motion × d_motion
        """
        if not t_indices or not d_indices:
            return [], t_indices, d_indices
        
        # 计算平均质量，选择权重配置
        avg_face_q = np.mean([detections[i].face_quality for i in d_indices])
        avg_body_q = np.mean([detections[i].body_quality for i in d_indices])
        weights = self._select_weights(avg_face_q, avg_body_q)
        
        # 构建代价矩阵
        cost_matrix = np.full((len(t_indices), len(d_indices)), 1e5, dtype=np.float32)
        
        for i, t_idx in enumerate(t_indices):
            track = tracks[t_idx]
            for j, d_idx in enumerate(d_indices):
                det = detections[d_idx]
                
                # 门控检查
                if not self.gating.check(track, det):
                    continue
                
                # 计算各距离
                d_face = self._face_distance(track, det)
                d_reid = self._reid_distance(track, det)
                d_motion = self._motion_distance(track, det)
                
                # 加权代价
                cost = (
                    weights['face'] * d_face +
                    weights['reid'] * d_reid +
                    weights['motion'] * d_motion
                )
                cost_matrix[i, j] = cost
        
        # 匈牙利算法
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matches = []
        remaining_t = list(t_indices)
        remaining_d = list(d_indices)
        
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < self.level2_cost_threshold:
                t_idx = t_indices[r]
                d_idx = d_indices[c]
                matches.append((t_idx, d_idx))
                remaining_t.remove(t_idx)
                remaining_d.remove(d_idx)
        
        return matches, remaining_t, remaining_d
    
    def _level3_loose_match(
        self,
        tracks: List[Track],
        detections: List[Detection],
        t_indices: List[int],
        d_indices: List[int]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Level 3: 宽松匹配
        
        使用更依赖运动的权重，阈值放宽
        """
        if not t_indices or not d_indices:
            return [], t_indices, d_indices
        
        # Level 3使用固定权重，更依赖运动
        weights = {'face': 0.20, 'reid': 0.30, 'motion': 0.50}
        
        cost_matrix = np.full((len(t_indices), len(d_indices)), 1e5, dtype=np.float32)
        
        for i, t_idx in enumerate(t_indices):
            track = tracks[t_idx]
            for j, d_idx in enumerate(d_indices):
                det = detections[d_idx]
                
                # Level 3不使用严格门控
                d_face = self._face_distance(track, det)
                d_reid = self._reid_distance(track, det)
                d_motion = self._motion_distance(track, det)
                
                cost = (
                    weights['face'] * d_face +
                    weights['reid'] * d_reid +
                    weights['motion'] * d_motion
                )
                cost_matrix[i, j] = cost
        
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matches = []
        remaining_t = list(t_indices)
        remaining_d = list(d_indices)
        
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < self.level3_cost_threshold:
                t_idx = t_indices[r]
                d_idx = d_indices[c]
                matches.append((t_idx, d_idx))
                remaining_t.remove(t_idx)
                remaining_d.remove(d_idx)
        
        return matches, remaining_t, remaining_d
    
    def _select_weights(self, face_q: float, body_q: float) -> Dict[str, float]:
        """根据质量选择权重"""
        if face_q >= 0.8:
            return self.adaptive_weights['face_clear']
        elif face_q < 0.5 and body_q >= 0.7:
            return self.adaptive_weights['face_poor']
        else:
            return self.adaptive_weights['default']
    
    def _face_distance(self, track: Track, det: Detection) -> float:
        """计算人脸特征距离"""
        if track.face_feature is None or det.face_embedding is None:
            return 1.0
        return float(1 - np.dot(track.face_feature, det.face_embedding))
    
    def _reid_distance(self, track: Track, det: Detection) -> float:
        """计算ReID特征距离"""
        if track.body_feature is None or det.body_embedding is None:
            return 1.0
        return float(1 - np.dot(track.body_feature, det.body_embedding))
    
    def _motion_distance(self, track: Track, det: Detection) -> float:
        """计算运动距离 (归一化马氏距离)"""
        if track.kalman is None:
            return 0.5
        
        maha = track.kalman.mahalanobis_distance(det.body_bbox)
        return float(min(maha / KalmanBoxTracker.CHI2_THRESHOLD_95, 1.0))
