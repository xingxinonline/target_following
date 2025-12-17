"""
自适应权重融合模块

根据质量分数动态调整特征融合权重:
- 人脸清晰 (q_face ≥ 0.8): {'face': 0.55, 'reid': 0.30, 'motion': 0.15}
- 人脸模糊 (q_face < 0.5): {'face': 0.15, 'reid': 0.55, 'motion': 0.30}
- 快速运动: {'face': 0.20, 'reid': 0.30, 'motion': 0.50}
- 默认: {'face': 0.35, 'reid': 0.40, 'motion': 0.25}
"""

from typing import Dict, List, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class WeightConfig:
    """权重配置"""
    face: float
    reid: float
    motion: float
    
    def to_dict(self) -> Dict[str, float]:
        return {'face': self.face, 'reid': self.reid, 'motion': self.motion}
    
    def normalize(self) -> 'WeightConfig':
        """归一化权重"""
        total = self.face + self.reid + self.motion
        if total > 0:
            return WeightConfig(
                face=self.face / total,
                reid=self.reid / total,
                motion=self.motion / total
            )
        return self


class WeightFusion:
    """自适应权重融合"""
    
    def __init__(
        self,
        # 场景权重配置
        high_face_quality: Dict[str, float] = None,
        low_face_quality: Dict[str, float] = None,
        fast_motion: Dict[str, float] = None,
        default: Dict[str, float] = None,
        # 阈值
        high_face_threshold: float = 0.8,
        low_face_threshold: float = 0.5,
        velocity_threshold: float = 50.0,
        # EMA 平滑
        ema_alpha: float = 0.8
    ):
        """
        初始化权重融合器。
        
        Args:
            high_face_quality: 高质量人脸权重
            low_face_quality: 低质量人脸权重
            fast_motion: 快速运动权重
            default: 默认权重
            high_face_threshold: 高质量人脸阈值
            low_face_threshold: 低质量人脸阈值
            velocity_threshold: 速度阈值（像素/帧）
            ema_alpha: 权重平滑系数
        """
        self.weights_high_face = WeightConfig(
            **(high_face_quality or {'face': 0.55, 'reid': 0.30, 'motion': 0.15})
        )
        self.weights_low_face = WeightConfig(
            **(low_face_quality or {'face': 0.15, 'reid': 0.55, 'motion': 0.30})
        )
        self.weights_fast_motion = WeightConfig(
            **(fast_motion or {'face': 0.20, 'reid': 0.30, 'motion': 0.50})
        )
        self.weights_default = WeightConfig(
            **(default or {'face': 0.35, 'reid': 0.40, 'motion': 0.25})
        )
        
        self.high_face_threshold = high_face_threshold
        self.low_face_threshold = low_face_threshold
        self.velocity_threshold = velocity_threshold
        self.ema_alpha = ema_alpha
        
        # EMA 状态
        self._prev_weights: Optional[WeightConfig] = None
        
    def compute_weights(
        self,
        face_quality: float,
        body_quality: float,
        velocity: float = 0.0,
        use_ema: bool = True
    ) -> Dict[str, float]:
        """
        计算自适应权重。
        
        Args:
            face_quality: 人脸质量分数 [0, 1]
            body_quality: 人体质量分数 [0, 1]
            velocity: 目标速度（像素/帧）
            use_ema: 是否使用 EMA 平滑
            
        Returns:
            权重字典 {'face': w_f, 'reid': w_r, 'motion': w_m}
        """
        # 选择基础权重
        if face_quality >= self.high_face_threshold:
            weights = self.weights_high_face
        elif face_quality < self.low_face_threshold and body_quality >= 0.7:
            weights = self.weights_low_face
        elif velocity > self.velocity_threshold:
            weights = self.weights_fast_motion
        else:
            weights = self.weights_default
        
        # EMA 平滑
        if use_ema and self._prev_weights is not None:
            weights = WeightConfig(
                face=self.ema_alpha * self._prev_weights.face + (1 - self.ema_alpha) * weights.face,
                reid=self.ema_alpha * self._prev_weights.reid + (1 - self.ema_alpha) * weights.reid,
                motion=self.ema_alpha * self._prev_weights.motion + (1 - self.ema_alpha) * weights.motion
            )
        
        self._prev_weights = weights
        
        return weights.normalize().to_dict()
    
    def compute_batch_weights(
        self,
        face_qualities: List[float],
        body_qualities: List[float],
        velocities: Optional[List[float]] = None
    ) -> Dict[str, float]:
        """
        计算批量平均权重（用于全局匹配）。
        
        Args:
            face_qualities: 人脸质量分数列表
            body_qualities: 人体质量分数列表
            velocities: 速度列表（可选）
            
        Returns:
            平均权重
        """
        if not face_qualities:
            return self.weights_default.to_dict()
        
        n = len(face_qualities)
        if velocities is None:
            velocities = [0.0] * n
            
        # 收集所有权重
        all_weights = []
        for fq, bq, v in zip(face_qualities, body_qualities, velocities):
            w = self.compute_weights(fq, bq, v, use_ema=False)
            all_weights.append(w)
        
        # 计算平均
        avg_weights = {
            'face': np.mean([w['face'] for w in all_weights]),
            'reid': np.mean([w['reid'] for w in all_weights]),
            'motion': np.mean([w['motion'] for w in all_weights])
        }
        
        # 归一化
        total = sum(avg_weights.values())
        if total > 0:
            for k in avg_weights:
                avg_weights[k] /= total
                
        return avg_weights
    
    def quality_gated_update(
        self,
        current_quality: float,
        threshold: float = 0.75
    ) -> bool:
        """
        质量门控：决定是否更新外观库。
        
        Args:
            current_quality: 当前质量分数
            threshold: 质量门槛
            
        Returns:
            是否应该更新
        """
        return current_quality >= threshold


class ConfidenceEstimator:
    """置信度估计器"""
    
    def __init__(
        self,
        ema_alpha: float = 0.8,
        confirm_threshold: float = 0.65
    ):
        """
        初始化置信度估计器。
        
        Args:
            ema_alpha: EMA 平滑系数
            confirm_threshold: 确认阈值
        """
        self.ema_alpha = ema_alpha
        self.confirm_threshold = confirm_threshold
        
    def compute_confidence(
        self,
        detection_score: float,
        face_quality: float,
        body_quality: float,
        match_cost: float
    ) -> float:
        """
        计算综合置信度。
        
        Args:
            detection_score: 检测置信度
            face_quality: 人脸质量
            body_quality: 人体质量
            match_cost: 匹配代价（越低越好）
            
        Returns:
            综合置信度 [0, 1]
        """
        # 匹配分数（代价转换为分数）
        match_score = 1.0 - min(match_cost, 1.0)
        
        # 质量分数
        quality_score = max(face_quality, body_quality)
        
        # 加权组合
        confidence = (
            0.4 * detection_score +
            0.3 * match_score +
            0.3 * quality_score
        )
        
        return float(np.clip(confidence, 0, 1))
    
    def smooth_confidence(
        self,
        current: float,
        previous: float
    ) -> float:
        """
        EMA 平滑置信度。
        
        Args:
            current: 当前置信度
            previous: 上一帧置信度
            
        Returns:
            平滑后的置信度
        """
        return self.ema_alpha * previous + (1 - self.ema_alpha) * current
    
    def should_confirm(
        self,
        confidence: float,
        consecutive_frames: int,
        required_frames: int = 5
    ) -> bool:
        """
        判断是否应该确认身份。
        
        Args:
            confidence: 当前置信度
            consecutive_frames: 连续满足条件的帧数
            required_frames: 确认所需帧数
            
        Returns:
            是否应该确认
        """
        return (
            confidence >= self.confirm_threshold and
            consecutive_frames >= required_frames
        )
