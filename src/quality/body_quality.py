"""人体质量评估模块"""
from typing import Tuple, Dict, Optional
import numpy as np


class BodyQualityEstimator:
    """
    人体质量评估器
    
    质量分数: q_b = 0.25×area_ratio + 0.40×completeness + 0.20×blur + 0.15×aspect_ratio
    
    使用方式:
        estimator = BodyQualityEstimator()
        # 方式1: 传入 bbox 和完整图像
        quality = estimator.compute(bbox, image)
        # 方式2: 传入裁剪后的人体图像和元信息
        quality, details = estimator.compute_crop(body_crop, bbox, image_size)
    """
    
    def __init__(
        self,
        area_ratio_weight: float = 0.25,
        completeness_weight: float = 0.40,
        blur_weight: float = 0.20,
        aspect_ratio_weight: float = 0.15,
        min_area_ratio: float = 0.01,
        optimal_area_range: Tuple[float, float] = (0.05, 0.30),
        edge_margin: int = 5,
        truncation_penalty: float = 0.25,
        optimal_aspect_ratio: float = 0.45,
        aspect_ratio_sigma: float = 0.2,
        blur_threshold: float = 50.0,
        clear_threshold: float = 500.0,
    ):
        """
        初始化人体质量评估器
        
        Args:
            area_ratio_weight: 面积比例权重
            completeness_weight: 完整度权重
            blur_weight: 清晰度权重
            aspect_ratio_weight: 宽高比权重
            min_area_ratio: 最小面积比例
            optimal_area_range: 最佳面积比例范围
            edge_margin: 边缘判断边距 (pixels)
            truncation_penalty: 截断惩罚
            optimal_aspect_ratio: 最佳宽高比 (w/h)
            aspect_ratio_sigma: 宽高比容差
            blur_threshold: 模糊阈值
            clear_threshold: 清晰阈值
        """
        self.area_ratio_weight = area_ratio_weight
        self.completeness_weight = completeness_weight
        self.blur_weight = blur_weight
        self.aspect_ratio_weight = aspect_ratio_weight
        
        self.min_area_ratio = min_area_ratio
        self.optimal_area_range = optimal_area_range
        self.edge_margin = edge_margin
        self.truncation_penalty = truncation_penalty
        self.optimal_aspect_ratio = optimal_aspect_ratio
        self.aspect_ratio_sigma = aspect_ratio_sigma
        self.blur_threshold = blur_threshold
        self.clear_threshold = clear_threshold
    
    def compute(
        self,
        bbox: np.ndarray,
        image: np.ndarray,
    ) -> float:
        """
        便捷接口: 从 bbox 和完整图像计算质量分数
        
        Args:
            bbox: 边界框 [x1, y1, x2, y2]
            image: 完整图像 (H, W, 3)
            
        Returns:
            总质量分数 [0, 1]
        """
        # 获取图像尺寸
        h, w = image.shape[:2]
        image_size = (h, w)
        
        # 提取裁剪区域
        x1, y1, x2, y2 = bbox.astype(np.int32)
        
        # 边界检查
        x1_clip = max(0, x1)
        y1_clip = max(0, y1)
        x2_clip = min(w, x2)
        y2_clip = min(h, y2)
        
        # 检查有效性
        if x2_clip <= x1_clip or y2_clip <= y1_clip:
            return 0.0
        
        body_crop = image[y1_clip:y2_clip, x1_clip:x2_clip]
        
        # 检查裁剪结果
        if body_crop.size == 0:
            return 0.0
        
        # 计算质量
        quality, _ = self.compute_crop(body_crop, bbox, image_size)
        return quality
    
    def compute_crop(
        self,
        body_crop: np.ndarray,
        bbox: np.ndarray,
        image_size: Tuple[int, int],
    ) -> Tuple[float, Dict[str, float]]:
        """
        计算人体质量分数
        
        Args:
            body_crop: 人体裁剪图像 (H, W, 3)
            bbox: 边界框 [x1, y1, x2, y2]
            image_size: 原始图像尺寸 (H, W)
            
        Returns:
            - 总质量分数 [0, 1]
            - 各分项分数字典
        """
        # 计算各分项
        q_area = self._compute_area_ratio(bbox, image_size)
        q_completeness = self._compute_completeness(bbox, image_size)
        q_blur = self._compute_blur(body_crop)
        q_ar = self._compute_aspect_ratio(bbox)
        
        # 加权融合
        q_total = (
            self.area_ratio_weight * q_area +
            self.completeness_weight * q_completeness +
            self.blur_weight * q_blur +
            self.aspect_ratio_weight * q_ar
        )
        
        details = {
            'area_ratio': q_area,
            'completeness': q_completeness,
            'blur': q_blur,
            'aspect_ratio': q_ar,
            'total': q_total
        }
        
        return float(np.clip(q_total, 0, 1)), details
    
    def _compute_area_ratio(
        self,
        bbox: np.ndarray,
        image_size: Tuple[int, int]
    ) -> float:
        """
        计算面积比例分数
        
        太小的目标特征不可靠，太大可能是局部裁剪
        """
        img_h, img_w = image_size
        img_area = img_h * img_w
        
        x1, y1, x2, y2 = bbox
        box_area = (x2 - x1) * (y2 - y1)
        
        area_ratio = box_area / (img_area + 1e-6)
        
        if area_ratio < self.min_area_ratio:
            return area_ratio / self.min_area_ratio
        elif area_ratio < self.optimal_area_range[0]:
            return 0.6 + 0.4 * (area_ratio - self.min_area_ratio) / (self.optimal_area_range[0] - self.min_area_ratio)
        elif area_ratio <= self.optimal_area_range[1]:
            return 1.0
        else:
            # 超过最佳范围，可能是局部裁剪
            return max(0.5, 1.0 - (area_ratio - self.optimal_area_range[1]) * 2)
    
    def _compute_completeness(
        self,
        bbox: np.ndarray,
        image_size: Tuple[int, int]
    ) -> float:
        """
        计算完整度分数
        
        检测边界框是否被图像边缘截断
        """
        img_h, img_w = image_size
        x1, y1, x2, y2 = bbox
        
        truncation_count = 0
        
        # 检查四条边是否接近图像边缘
        if x1 < self.edge_margin:
            truncation_count += 1
        if y1 < self.edge_margin:
            truncation_count += 1
        if x2 > img_w - self.edge_margin:
            truncation_count += 1
        if y2 > img_h - self.edge_margin:
            truncation_count += 1
        
        # 每条边截断都有惩罚
        completeness = 1.0 - truncation_count * self.truncation_penalty
        
        return max(0.0, completeness)
    
    def _compute_blur(self, body_crop: np.ndarray) -> float:
        """
        计算清晰度分数 (基于Laplacian方差)
        """
        import cv2
        
        try:
            # 转灰度
            if len(body_crop.shape) == 3:
                gray = cv2.cvtColor(body_crop, cv2.COLOR_RGB2GRAY)
            else:
                gray = body_crop
            
            # 下采样加速计算 (人体图像通常较大)
            h, w = gray.shape[:2]
            if max(h, w) > 128:
                scale = 128 / max(h, w)
                gray = cv2.resize(gray, None, fx=scale, fy=scale)
            
            # Laplacian方差
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            variance = laplacian.var()
            
            # 映射到[0, 1]
            if variance < self.blur_threshold:
                return variance / self.blur_threshold * 0.5
            elif variance < self.clear_threshold:
                return 0.5 + 0.5 * (variance - self.blur_threshold) / (self.clear_threshold - self.blur_threshold)
            else:
                return 1.0
        except Exception:
            return 0.5
    
    def _compute_aspect_ratio(self, bbox: np.ndarray) -> float:
        """
        计算宽高比分数
        
        正常站立人体宽高比约0.4-0.5
        """
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        
        if h < 1:
            return 0.0
        
        aspect_ratio = w / h
        
        # 高斯惩罚
        deviation = abs(aspect_ratio - self.optimal_aspect_ratio)
        score = np.exp(-(deviation ** 2) / (2 * self.aspect_ratio_sigma ** 2))
        
        return float(score)
    
    def __call__(
        self,
        body_crop: np.ndarray,
        bbox: np.ndarray,
        image_size: Tuple[int, int],
    ) -> Tuple[float, Dict[str, float]]:
        """允许直接调用"""
        return self.compute(body_crop, bbox, image_size)
