"""Kalman滤波器模块"""
from typing import Tuple, Optional
import numpy as np


class KalmanBoxTracker:
    """
    Kalman滤波器用于边界框轨迹预测
    
    状态向量: [u, v, s, r, u̇, v̇, ṡ]
    - u, v: 边界框中心坐标
    - s: 边界框面积
    - r: 宽高比 (假设恒定)
    - u̇, v̇, ṡ: 对应的速度
    
    观测向量: [u, v, s, r]
    """
    
    # 马氏距离阈值 (χ² 95%, df=4)
    CHI2_THRESHOLD_95 = 9.488
    CHI2_THRESHOLD_99 = 13.277
    
    def __init__(
        self,
        bbox: np.ndarray,
        process_noise_position: float = 1.0,
        process_noise_velocity: float = 0.01,
        process_noise_scale_velocity: float = 0.0001,
        measurement_noise_position: float = 1.0,
        measurement_noise_scale: float = 10.0,
        measurement_noise_ratio: float = 1.0,
        initial_covariance: float = 10.0,
    ):
        """
        初始化Kalman滤波器
        
        Args:
            bbox: 初始边界框 [x1, y1, x2, y2]
            process_noise_position: 位置过程噪声
            process_noise_velocity: 速度过程噪声
            process_noise_scale_velocity: 面积速度过程噪声
            measurement_noise_position: 位置观测噪声
            measurement_noise_scale: 面积观测噪声
            measurement_noise_ratio: 宽高比观测噪声
            initial_covariance: 初始协方差
        """
        # 状态维度和观测维度
        self.dim_x = 7  # [u, v, s, r, u̇, v̇, ṡ]
        self.dim_z = 4  # [u, v, s, r]
        
        # 初始化状态
        self.x = np.zeros((self.dim_x, 1), dtype=np.float32)
        measurement = self._bbox_to_z(bbox)
        self.x[:4, 0] = measurement
        
        # 状态转移矩阵 F
        self.F = np.eye(self.dim_x, dtype=np.float32)
        self.F[0, 4] = 1  # u += u̇
        self.F[1, 5] = 1  # v += v̇
        self.F[2, 6] = 1  # s += ṡ
        
        # 观测矩阵 H
        self.H = np.zeros((self.dim_z, self.dim_x), dtype=np.float32)
        self.H[:4, :4] = np.eye(4)
        
        # 过程噪声协方差 Q
        self.Q = np.diag([
            process_noise_position,     # u
            process_noise_position,     # v
            process_noise_position,     # s
            process_noise_position,     # r (实际不变)
            process_noise_velocity,     # u̇
            process_noise_velocity,     # v̇
            process_noise_scale_velocity  # ṡ
        ]).astype(np.float32)
        
        # 观测噪声协方差 R
        self.R = np.diag([
            measurement_noise_position,  # u
            measurement_noise_position,  # v
            measurement_noise_scale,     # s
            measurement_noise_ratio      # r
        ]).astype(np.float32)
        
        # 状态协方差 P
        self.P = np.eye(self.dim_x, dtype=np.float32) * initial_covariance
        # 速度的初始不确定性更大
        self.P[4:, 4:] *= 100
        
        # 缓存预测结果
        self._predicted_x: Optional[np.ndarray] = None
        self._predicted_P: Optional[np.ndarray] = None
    
    @staticmethod
    def _bbox_to_z(bbox: np.ndarray) -> np.ndarray:
        """
        将边界框转换为观测向量
        
        Args:
            bbox: [x1, y1, x2, y2]
            
        Returns:
            [u, v, s, r] - 中心坐标、面积、宽高比
        """
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        
        u = x1 + w / 2
        v = y1 + h / 2
        s = w * h
        r = w / (h + 1e-6)
        
        return np.array([u, v, s, r], dtype=np.float32)
    
    @staticmethod
    def _z_to_bbox(z: np.ndarray) -> np.ndarray:
        """
        将观测向量转换为边界框
        
        Args:
            z: [u, v, s, r]
            
        Returns:
            [x1, y1, x2, y2]
        """
        u, v, s, r = z
        
        # 从面积和宽高比恢复宽高
        # s = w * h, r = w / h
        # => w = sqrt(s * r), h = sqrt(s / r)
        s = max(s, 1)  # 避免负面积
        r = max(r, 0.1)  # 避免极端宽高比
        
        w = np.sqrt(s * r)
        h = np.sqrt(s / r)
        
        x1 = u - w / 2
        y1 = v - h / 2
        x2 = u + w / 2
        y2 = v + h / 2
        
        return np.array([x1, y1, x2, y2], dtype=np.float32)
    
    def predict(self) -> np.ndarray:
        """
        预测下一状态
        
        Returns:
            预测的边界框 [x1, y1, x2, y2]
        """
        # 状态预测
        self._predicted_x = self.F @ self.x
        
        # 协方差预测
        self._predicted_P = self.F @ self.P @ self.F.T + self.Q
        
        # 面积不能为负
        if self._predicted_x[2, 0] < 1:
            self._predicted_x[2, 0] = 1
        
        return self._z_to_bbox(self._predicted_x[:4, 0])
    
    def update(self, bbox: np.ndarray) -> np.ndarray:
        """
        用观测更新状态
        
        Args:
            bbox: 观测边界框 [x1, y1, x2, y2]
            
        Returns:
            更新后的边界框 [x1, y1, x2, y2]
        """
        # 确保已预测
        if self._predicted_x is None:
            self.predict()
        
        # 观测向量
        z = self._bbox_to_z(bbox).reshape(-1, 1)
        
        # 卡尔曼增益
        S = self.H @ self._predicted_P @ self.H.T + self.R
        K = self._predicted_P @ self.H.T @ np.linalg.inv(S)
        
        # 状态更新
        y = z - self.H @ self._predicted_x  # 残差
        self.x = self._predicted_x + K @ y
        
        # 协方差更新
        I = np.eye(self.dim_x)
        self.P = (I - K @ self.H) @ self._predicted_P
        
        # 清除预测缓存
        self._predicted_x = None
        self._predicted_P = None
        
        return self._z_to_bbox(self.x[:4, 0])
    
    def get_state(self) -> np.ndarray:
        """
        获取当前边界框状态
        
        Returns:
            当前边界框 [x1, y1, x2, y2]
        """
        return self._z_to_bbox(self.x[:4, 0])
    
    def get_velocity(self) -> Tuple[float, float]:
        """
        获取当前速度
        
        Returns:
            (u̇, v̇) 中心点速度
        """
        return float(self.x[4, 0]), float(self.x[5, 0])
    
    def mahalanobis_distance(self, bbox: np.ndarray) -> float:
        """
        计算观测与预测之间的马氏距离
        
        Args:
            bbox: 观测边界框 [x1, y1, x2, y2]
            
        Returns:
            马氏距离
        """
        # 确保已预测
        if self._predicted_x is None:
            self.predict()
        
        # 观测向量
        z = self._bbox_to_z(bbox).reshape(-1, 1)
        
        # 预测观测
        z_pred = self.H @ self._predicted_x
        
        # 残差
        y = z - z_pred
        
        # 残差协方差
        S = self.H @ self._predicted_P @ self.H.T + self.R
        
        # 马氏距离
        try:
            S_inv = np.linalg.inv(S)
            d2_matrix = y.T @ S_inv @ y
            d2 = float(d2_matrix.item())  # 使用 .item() 避免弃用警告
        except np.linalg.LinAlgError:
            d2 = float('inf')
        
        return d2
    
    def gating_distance(
        self,
        bbox: np.ndarray,
        threshold: float = CHI2_THRESHOLD_95
    ) -> Tuple[float, bool]:
        """
        门控距离检测
        
        Args:
            bbox: 观测边界框
            threshold: 马氏距离阈值
            
        Returns:
            (马氏距离, 是否通过门控)
        """
        d2 = self.mahalanobis_distance(bbox)
        return d2, d2 <= threshold
    
    def motion_confidence(self, bbox: np.ndarray) -> float:
        """
        计算运动一致性置信度
        
        Args:
            bbox: 观测边界框
            
        Returns:
            置信度 [0, 1]
        """
        d2 = self.mahalanobis_distance(bbox)
        
        # 将马氏距离映射到[0, 1]
        # 使用sigmoid-like函数
        confidence = np.exp(-d2 / (2 * self.CHI2_THRESHOLD_95))
        
        return float(np.clip(confidence, 0, 1))


def iou(bbox1: np.ndarray, bbox2: np.ndarray) -> float:
    """
    计算两个边界框的IoU
    
    Args:
        bbox1: [x1, y1, x2, y2]
        bbox2: [x1, y1, x2, y2]
        
    Returns:
        IoU值
    """
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    
    union_area = area1 + area2 - inter_area + 1e-6
    
    return inter_area / union_area


def iou_batch(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    """
    批量计算IoU
    
    Args:
        bboxes1: (N, 4)
        bboxes2: (M, 4)
        
    Returns:
        IoU矩阵 (N, M)
    """
    n = len(bboxes1)
    m = len(bboxes2)
    
    if n == 0 or m == 0:
        return np.zeros((n, m))
    
    # 扩展维度便于广播
    bboxes1 = bboxes1[:, np.newaxis, :]  # (N, 1, 4)
    bboxes2 = bboxes2[np.newaxis, :, :]  # (1, M, 4)
    
    # 计算交集
    x1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    y1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    x2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    y2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    
    inter_area = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    
    # 计算各自面积
    area1 = (bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
    area2 = (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1])
    
    # 并集
    union_area = area1 + area2 - inter_area + 1e-6
    
    return inter_area / union_area
