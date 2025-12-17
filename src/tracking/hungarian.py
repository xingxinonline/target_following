"""
匈牙利算法 - 最优匹配

使用 scipy 的线性分配算法实现检测与轨迹的最优匹配。
"""

from typing import List, Tuple, Optional
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None


class HungarianMatcher:
    """匈牙利算法匹配器"""
    
    def __init__(self, max_cost: float = 0.7):
        """
        初始化匹配器。
        
        Args:
            max_cost: 最大代价阈值，超过此值不匹配
        """
        self.max_cost = max_cost
        
    def match(
        self,
        cost_matrix: np.ndarray
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        执行匈牙利匹配。
        
        Args:
            cost_matrix: 代价矩阵 (N_tracks, M_detections)
            
        Returns:
            - matches: 匹配对列表 [(track_idx, det_idx), ...]
            - unmatched_tracks: 未匹配的轨迹索引列表
            - unmatched_detections: 未匹配的检测索引列表
        """
        if cost_matrix.size == 0:
            return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))
        
        n_tracks, n_dets = cost_matrix.shape
        
        if linear_sum_assignment is None:
            # 回退到简单的贪婪匹配
            return self._greedy_match(cost_matrix)
        
        # 使用 scipy 的线性分配
        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        
        matches = []
        unmatched_tracks = set(range(n_tracks))
        unmatched_detections = set(range(n_dets))
        
        for row, col in zip(row_indices, col_indices):
            if cost_matrix[row, col] <= self.max_cost:
                matches.append((row, col))
                unmatched_tracks.discard(row)
                unmatched_detections.discard(col)
                
        return matches, list(unmatched_tracks), list(unmatched_detections)
    
    def _greedy_match(
        self,
        cost_matrix: np.ndarray
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        贪婪匹配（作为 scipy 不可用时的回退）。
        
        Args:
            cost_matrix: 代价矩阵
            
        Returns:
            matches, unmatched_tracks, unmatched_detections
        """
        n_tracks, n_dets = cost_matrix.shape
        
        matches = []
        matched_tracks = set()
        matched_dets = set()
        
        # 按代价排序
        indices = np.argsort(cost_matrix.ravel())
        
        for idx in indices:
            row = idx // n_dets
            col = idx % n_dets
            cost = cost_matrix[row, col]
            
            if cost > self.max_cost:
                break
                
            if row not in matched_tracks and col not in matched_dets:
                matches.append((row, col))
                matched_tracks.add(row)
                matched_dets.add(col)
                
        unmatched_tracks = [i for i in range(n_tracks) if i not in matched_tracks]
        unmatched_dets = [i for i in range(n_dets) if i not in matched_dets]
        
        return matches, unmatched_tracks, unmatched_dets


def build_cost_matrix(
    track_features: List[np.ndarray],
    det_features: List[np.ndarray],
    track_bboxes: np.ndarray,
    det_bboxes: np.ndarray,
    weights: dict,
    face_features: Optional[Tuple[List, List]] = None,
    motion_costs: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    构建多特征代价矩阵。
    
    C = w_face × d_face + w_reid × d_reid + w_motion × d_motion
    
    Args:
        track_features: 轨迹 ReID 特征列表
        det_features: 检测 ReID 特征列表
        track_bboxes: 轨迹边界框 (N, 4)
        det_bboxes: 检测边界框 (M, 4)
        weights: 权重字典 {'face': w_f, 'reid': w_r, 'motion': w_m}
        face_features: 可选的人脸特征 (track_face_feats, det_face_feats)
        motion_costs: 可选的运动代价矩阵 (N, M)
        
    Returns:
        代价矩阵 (N, M)
    """
    n_tracks = len(track_features)
    n_dets = len(det_features)
    
    if n_tracks == 0 or n_dets == 0:
        return np.zeros((n_tracks, n_dets))
    
    # ReID 特征距离 (余弦距离)
    reid_cost = np.zeros((n_tracks, n_dets))
    for i, t_feat in enumerate(track_features):
        if t_feat is None:
            reid_cost[i, :] = 1.0
            continue
        for j, d_feat in enumerate(det_features):
            if d_feat is None:
                reid_cost[i, j] = 1.0
            else:
                # 余弦距离 = 1 - 余弦相似度
                sim = np.dot(t_feat, d_feat)
                reid_cost[i, j] = 1.0 - sim
    
    # 人脸特征距离
    face_cost = np.ones((n_tracks, n_dets))
    if face_features is not None:
        track_face, det_face = face_features
        for i, t_feat in enumerate(track_face):
            if t_feat is None:
                continue
            for j, d_feat in enumerate(det_face):
                if d_feat is None:
                    continue
                sim = np.dot(t_feat, d_feat)
                face_cost[i, j] = 1.0 - sim
    
    # 运动代价（如果未提供则使用 IoU）
    if motion_costs is None:
        from src.tracking.kalman import iou_batch
        iou_matrix = iou_batch(track_bboxes, det_bboxes)
        motion_costs = 1.0 - iou_matrix
    
    # 组合代价
    w_face = weights.get('face', 0.35)
    w_reid = weights.get('reid', 0.40)
    w_motion = weights.get('motion', 0.25)
    
    cost_matrix = w_face * face_cost + w_reid * reid_cost + w_motion * motion_costs
    
    return cost_matrix
