"""人脸质量评估模块"""
from typing import Tuple, Optional, Dict, Union
import numpy as np


class FaceQualityEstimator:
    """
    人脸质量评估器
    
    质量分数: q_f = 0.35×geometry + 0.35×clarity + 0.30×occlusion
    
    使用方式:
        estimator = FaceQualityEstimator()
        # 方式1: 传入 bbox 和完整图像
        quality = estimator.compute(bbox, image)
        # 方式2: 传入裁剪后的人脸图像
        quality, details = estimator.compute_crop(face_crop)
    """
    
    def __init__(
        self,
        geometry_weight: float = 0.35,
        clarity_weight: float = 0.35,
        occlusion_weight: float = 0.30,
        min_size: int = 40,
        optimal_size: Tuple[int, int] = (80, 150),
        max_angle: float = 30.0,
        blur_threshold: float = 50.0,
        clear_threshold: float = 500.0,
        landmark_weight: float = 0.6,
        skin_ratio_weight: float = 0.4,
    ):
        """
        初始化人脸质量评估器
        
        Args:
            geometry_weight: 几何分数权重
            clarity_weight: 清晰度分数权重
            occlusion_weight: 遮挡分数权重
            min_size: 最小人脸尺寸 (pixels)
            optimal_size: 最佳人脸尺寸范围 (min, max)
            max_angle: 最大允许角度 (degrees)
            blur_threshold: 模糊阈值
            clear_threshold: 清晰阈值
            landmark_weight: 关键点权重
            skin_ratio_weight: 肤色比例权重
        """
        self.geometry_weight = geometry_weight
        self.clarity_weight = clarity_weight
        self.occlusion_weight = occlusion_weight
        
        self.min_size = min_size
        self.optimal_size = optimal_size
        self.max_angle = max_angle
        
        self.blur_threshold = blur_threshold
        self.clear_threshold = clear_threshold
        
        self.landmark_weight = landmark_weight
        self.skin_ratio_weight = skin_ratio_weight
    
    def compute(
        self,
        bbox: np.ndarray,
        image: np.ndarray,
        occlusion_mask: Optional[np.ndarray] = None,
    ) -> float:
        """
        便捷接口: 从 bbox 和完整图像计算质量分数
        
        Args:
            bbox: 边界框 [x1, y1, x2, y2]
            image: 完整图像 (H, W, 3)
            occlusion_mask: 遮挡掩码 (H, W) 可选
            
        Returns:
            总质量分数 [0, 1]
        """
        # 提取裁剪区域
        x1, y1, x2, y2 = bbox.astype(np.int32)
        h, w = image.shape[:2]
        
        # 边界检查
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        
        # 检查有效性
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        face_crop = image[y1:y2, x1:x2]
        
        # 检查裁剪结果
        if face_crop.size == 0:
            return 0.0
        
        # 计算质量
        quality, _ = self.compute_crop(face_crop, bbox=bbox)
        return quality
    
    def compute_crop(
        self,
        face_crop: np.ndarray,
        landmarks: Optional[np.ndarray] = None,
        bbox: Optional[np.ndarray] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """
        计算人脸质量分数
        
        Args:
            face_crop: 人脸裁剪图像 (H, W, 3)
            landmarks: 5点关键点 (5, 2) 可选
            bbox: 边界框 [x1, y1, x2, y2] 可选
            
        Returns:
            - 总质量分数 [0, 1]
            - 各分项分数字典
        """
        # 计算各分项
        q_geometry = self._compute_geometry(face_crop, landmarks, bbox)
        q_clarity = self._compute_clarity(face_crop)
        q_occlusion = self._compute_occlusion(face_crop, landmarks)
        
        # 加权融合
        q_total = (
            self.geometry_weight * q_geometry +
            self.clarity_weight * q_clarity +
            self.occlusion_weight * q_occlusion
        )
        
        details = {
            'geometry': q_geometry,
            'clarity': q_clarity,
            'occlusion': q_occlusion,
            'total': q_total
        }
        
        return float(np.clip(q_total, 0, 1)), details
    
    def _compute_geometry(
        self,
        face_crop: np.ndarray,
        landmarks: Optional[np.ndarray],
        bbox: Optional[np.ndarray]
    ) -> float:
        """
        计算几何质量分数
        
        考虑因素:
        - 人脸尺寸 (太小或太大都不好)
        - 姿态角度 (通过关键点估计)
        """
        h, w = face_crop.shape[:2]
        face_size = min(h, w)
        
        # 尺寸分数
        if face_size < self.min_size:
            size_score = face_size / self.min_size
        elif face_size < self.optimal_size[0]:
            size_score = 0.7 + 0.3 * (face_size - self.min_size) / (self.optimal_size[0] - self.min_size)
        elif face_size <= self.optimal_size[1]:
            size_score = 1.0
        else:
            # 超过最佳范围，稍微降分
            size_score = max(0.8, 1.0 - 0.1 * (face_size - self.optimal_size[1]) / self.optimal_size[1])
        
        # 姿态分数 (基于关键点)
        pose_score = 1.0
        if landmarks is not None and len(landmarks) >= 5:
            pose_score = self._estimate_pose_score(landmarks)
        
        # 宽高比分数
        aspect_ratio = w / (h + 1e-6)
        # 正常人脸宽高比约0.7-0.9
        if 0.7 <= aspect_ratio <= 0.9:
            ar_score = 1.0
        else:
            ar_score = max(0.5, 1.0 - abs(aspect_ratio - 0.8) * 2)
        
        return float(0.5 * size_score + 0.3 * pose_score + 0.2 * ar_score)
    
    def _estimate_pose_score(self, landmarks: np.ndarray) -> float:
        """
        基于关键点估计姿态分数
        
        5点关键点顺序: 左眼, 右眼, 鼻尖, 左嘴角, 右嘴角
        """
        try:
            left_eye = landmarks[0]
            right_eye = landmarks[1]
            nose = landmarks[2]
            
            # 眼睛连线的水平角度
            eye_dx = right_eye[0] - left_eye[0]
            eye_dy = right_eye[1] - left_eye[1]
            roll_angle = abs(np.arctan2(eye_dy, eye_dx + 1e-6) * 180 / np.pi)
            
            # 鼻子相对于眼睛中点的偏移 (估计yaw)
            eye_center = (left_eye + right_eye) / 2
            nose_offset_x = (nose[0] - eye_center[0]) / (eye_dx + 1e-6)
            yaw_estimate = abs(nose_offset_x) * 30  # 简单映射
            
            # 综合角度
            total_angle = roll_angle + yaw_estimate
            
            if total_angle <= self.max_angle * 0.5:
                return 1.0
            elif total_angle <= self.max_angle:
                return 1.0 - (total_angle - self.max_angle * 0.5) / (self.max_angle * 0.5) * 0.3
            else:
                return max(0.3, 1.0 - total_angle / 90)
        except Exception:
            return 0.7  # 默认分数
    
    def _compute_clarity(self, face_crop: np.ndarray) -> float:
        """
        计算清晰度分数 (基于Laplacian方差)
        """
        import cv2
        
        try:
            # 转灰度
            if len(face_crop.shape) == 3:
                gray = cv2.cvtColor(face_crop, cv2.COLOR_RGB2GRAY)
            else:
                gray = face_crop
            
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
    
    def _compute_occlusion(
        self,
        face_crop: np.ndarray,
        landmarks: Optional[np.ndarray]
    ) -> float:
        """
        计算遮挡分数
        
        基于:
        - 关键点可见性 (如果有)
        - 肤色区域比例
        """
        # 肤色检测
        skin_score = self._detect_skin_ratio(face_crop)
        
        # 关键点分数
        landmark_score = 1.0
        if landmarks is not None:
            # 简单检查关键点是否在合理范围内
            h, w = face_crop.shape[:2]
            valid_count = 0
            for lm in landmarks:
                if 0 <= lm[0] < w and 0 <= lm[1] < h:
                    valid_count += 1
            landmark_score = valid_count / len(landmarks)
        
        return float(
            self.landmark_weight * landmark_score +
            self.skin_ratio_weight * skin_score
        )
    
    def _detect_skin_ratio(self, face_crop: np.ndarray) -> float:
        """
        检测肤色区域比例
        """
        import cv2
        
        try:
            # 转YCrCb
            ycrcb = cv2.cvtColor(face_crop, cv2.COLOR_RGB2YCrCb)
            
            # 肤色范围 (经验值)
            lower = np.array([0, 133, 77], dtype=np.uint8)
            upper = np.array([255, 173, 127], dtype=np.uint8)
            
            mask = cv2.inRange(ycrcb, lower, upper)
            skin_ratio = np.sum(mask > 0) / (mask.size + 1e-6)
            
            # 正常人脸肤色占比约30%-70%
            if 0.3 <= skin_ratio <= 0.7:
                return 1.0
            elif skin_ratio < 0.3:
                return skin_ratio / 0.3
            else:
                return max(0.5, 1.0 - (skin_ratio - 0.7) / 0.3)
        except Exception:
            return 0.5
    
    def __call__(
        self,
        face_crop: np.ndarray,
        landmarks: Optional[np.ndarray] = None,
        bbox: Optional[np.ndarray] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """允许直接调用"""
        return self.compute(face_crop, landmarks, bbox)
