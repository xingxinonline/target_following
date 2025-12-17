"""
质量评估模块 (Layer 2)

人脸质量: q_f = 0.35×geo + 0.35×clr + 0.30×occ
人体质量: q_b = 0.25×area + 0.40×comp + 0.20×blur + 0.15×ar
"""

from typing import Tuple, Optional, Dict
import numpy as np


class QualityAssessor:
    """质量评估器"""
    
    def __init__(
        self,
        # 人脸质量权重
        face_geometry_weight: float = 0.35,
        face_clarity_weight: float = 0.35,
        face_occlusion_weight: float = 0.30,
        # 人体质量权重
        body_area_weight: float = 0.25,
        body_completeness_weight: float = 0.40,
        body_blur_weight: float = 0.20,
        body_aspect_weight: float = 0.15,
        # 参数
        min_face_size: int = 32,
        laplacian_threshold: float = 100,
        min_area_ratio: float = 0.01,
        optimal_aspect_ratio: float = 0.4,
        aspect_tolerance: float = 0.3
    ):
        """
        初始化质量评估器。
        
        Args:
            face_geometry_weight: 人脸几何权重
            face_clarity_weight: 人脸清晰度权重
            face_occlusion_weight: 人脸遮挡权重
            body_area_weight: 人体面积权重
            body_completeness_weight: 人体完整度权重
            body_blur_weight: 人体模糊度权重
            body_aspect_weight: 人体宽高比权重
            min_face_size: 最小人脸尺寸
            laplacian_threshold: 拉普拉斯方差阈值
            min_area_ratio: 最小面积占比
            optimal_aspect_ratio: 最佳宽高比
            aspect_tolerance: 宽高比容差
        """
        # 人脸权重
        self.face_geo_w = face_geometry_weight
        self.face_clr_w = face_clarity_weight
        self.face_occ_w = face_occlusion_weight
        
        # 人体权重
        self.body_area_w = body_area_weight
        self.body_comp_w = body_completeness_weight
        self.body_blur_w = body_blur_weight
        self.body_ar_w = body_aspect_weight
        
        # 参数
        self.min_face_size = min_face_size
        self.laplacian_threshold = laplacian_threshold
        self.min_area_ratio = min_area_ratio
        self.optimal_aspect_ratio = optimal_aspect_ratio
        self.aspect_tolerance = aspect_tolerance
        
    def compute_face_quality(
        self,
        face_image: np.ndarray,
        bbox: np.ndarray,
        image_shape: Tuple[int, int],
        landmarks: Optional[np.ndarray] = None
    ) -> Tuple[float, Dict[str, float]]:
        """
        计算人脸质量分数。
        
        q_f = 0.35×geo + 0.35×clr + 0.30×occ
        
        Args:
            face_image: 人脸区域图像
            bbox: 人脸边界框 [x1, y1, x2, y2]
            image_shape: 原图尺寸 (H, W)
            landmarks: 可选的人脸关键点
            
        Returns:
            - quality: 总质量分数 [0, 1]
            - components: 各分量分数
        """
        # 几何分数
        q_geometry = self._face_geometry_score(bbox, image_shape, landmarks)
        
        # 清晰度分数
        q_clarity = self._clarity_score(face_image)
        
        # 遮挡分数（简化：使用完整度近似）
        q_occlusion = self._face_occlusion_score(face_image, landmarks)
        
        # 加权求和
        quality = (
            self.face_geo_w * q_geometry +
            self.face_clr_w * q_clarity +
            self.face_occ_w * q_occlusion
        )
        
        components = {
            'geometry': q_geometry,
            'clarity': q_clarity,
            'occlusion': q_occlusion
        }
        
        return float(np.clip(quality, 0, 1)), components
    
    def compute_body_quality(
        self,
        body_image: np.ndarray,
        bbox: np.ndarray,
        image_shape: Tuple[int, int],
        keypoints: Optional[np.ndarray] = None
    ) -> Tuple[float, Dict[str, float]]:
        """
        计算人体质量分数。
        
        q_b = 0.25×area + 0.40×comp + 0.20×blur + 0.15×ar
        
        Args:
            body_image: 人体区域图像
            bbox: 人体边界框 [x1, y1, x2, y2]
            image_shape: 原图尺寸 (H, W)
            keypoints: 可选的人体关键点
            
        Returns:
            - quality: 总质量分数 [0, 1]
            - components: 各分量分数
        """
        # 面积占比分数
        q_area = self._area_ratio_score(bbox, image_shape)
        
        # 完整度分数
        q_completeness = self._body_completeness_score(bbox, image_shape, keypoints)
        
        # 模糊度分数
        q_blur = self._clarity_score(body_image)
        
        # 宽高比分数
        q_aspect = self._aspect_ratio_score(bbox)
        
        # 加权求和
        quality = (
            self.body_area_w * q_area +
            self.body_comp_w * q_completeness +
            self.body_blur_w * q_blur +
            self.body_ar_w * q_aspect
        )
        
        components = {
            'area_ratio': q_area,
            'completeness': q_completeness,
            'blur': q_blur,
            'aspect_ratio': q_aspect
        }
        
        return float(np.clip(quality, 0, 1)), components
    
    def _face_geometry_score(
        self,
        bbox: np.ndarray,
        image_shape: Tuple[int, int],
        landmarks: Optional[np.ndarray] = None
    ) -> float:
        """
        计算人脸几何分数（大小、位置、角度）。
        """
        h, w = image_shape
        x1, y1, x2, y2 = bbox
        
        face_w = x2 - x1
        face_h = y2 - y1
        
        # 尺寸分数
        size = min(face_w, face_h)
        size_score = min(size / self.min_face_size, 1.0) if size > 0 else 0
        
        # 位置分数（靠近中心更好）
        center_x = (x1 + x2) / 2 / w
        center_y = (y1 + y2) / 2 / h
        pos_score = 1.0 - (abs(center_x - 0.5) + abs(center_y - 0.5)) / 2
        
        # 角度分数（如果有关键点）
        angle_score = 1.0
        if landmarks is not None and len(landmarks) >= 5:
            # 简化：基于眼睛水平度
            left_eye = landmarks[0]
            right_eye = landmarks[1]
            eye_angle = abs(np.arctan2(
                right_eye[1] - left_eye[1],
                right_eye[0] - left_eye[0]
            ))
            angle_score = 1.0 - min(eye_angle / (np.pi / 6), 1.0)  # 30度内
        
        return 0.4 * size_score + 0.3 * pos_score + 0.3 * angle_score
    
    def _clarity_score(self, image: np.ndarray) -> float:
        """
        计算清晰度分数（拉普拉斯方差）。
        """
        import cv2
        
        if image is None or image.size == 0:
            return 0.0
            
        # 转灰度
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        # 拉普拉斯方差
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()
        
        # 归一化
        score = min(variance / self.laplacian_threshold, 1.0)
        
        return score
    
    def _face_occlusion_score(
        self,
        face_image: np.ndarray,
        landmarks: Optional[np.ndarray] = None
    ) -> float:
        """
        计算人脸遮挡分数。
        
        简化实现：基于关键点可见性或图像统计。
        """
        if face_image is None or face_image.size == 0:
            return 0.0
            
        # 如果有关键点，检查可见性
        if landmarks is not None and len(landmarks) >= 5:
            # 假设关键点有置信度或可见性标记
            visible_count = sum(1 for lm in landmarks if len(lm) < 3 or lm[2] > 0.5)
            return visible_count / len(landmarks)
        
        # 否则使用图像统计（简化：假设无遮挡）
        return 0.8
    
    def _area_ratio_score(
        self,
        bbox: np.ndarray,
        image_shape: Tuple[int, int]
    ) -> float:
        """
        计算面积占比分数。
        """
        h, w = image_shape
        x1, y1, x2, y2 = bbox
        
        box_area = (x2 - x1) * (y2 - y1)
        image_area = h * w
        
        ratio = box_area / (image_area + 1e-6)
        
        # 太小或太大都不好
        if ratio < self.min_area_ratio:
            return ratio / self.min_area_ratio
        elif ratio > 0.8:
            return 1.0 - (ratio - 0.8) / 0.2
        else:
            # 最佳范围 [min_area_ratio, 0.5]
            return min(1.0, ratio / 0.3)
    
    def _body_completeness_score(
        self,
        bbox: np.ndarray,
        image_shape: Tuple[int, int],
        keypoints: Optional[np.ndarray] = None
    ) -> float:
        """
        计算人体完整度分数。
        """
        h, w = image_shape
        x1, y1, x2, y2 = bbox
        
        # 边界检查：是否被裁剪
        margin = 5
        is_cropped = (
            x1 <= margin or y1 <= margin or
            x2 >= w - margin or y2 >= h - margin
        )
        
        base_score = 0.6 if is_cropped else 1.0
        
        # 如果有关键点，计算可见率
        if keypoints is not None and len(keypoints) > 0:
            visible = sum(1 for kp in keypoints if len(kp) < 3 or kp[2] > 0.5)
            keypoint_score = visible / len(keypoints)
            return 0.5 * base_score + 0.5 * keypoint_score
        
        return base_score
    
    def _aspect_ratio_score(self, bbox: np.ndarray) -> float:
        """
        计算宽高比分数。
        """
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        
        if h <= 0:
            return 0.0
            
        ar = w / h
        
        # 与最佳宽高比的偏差
        deviation = abs(ar - self.optimal_aspect_ratio)
        
        if deviation <= self.aspect_tolerance:
            return 1.0
        else:
            return max(0, 1.0 - (deviation - self.aspect_tolerance) / self.aspect_tolerance)
